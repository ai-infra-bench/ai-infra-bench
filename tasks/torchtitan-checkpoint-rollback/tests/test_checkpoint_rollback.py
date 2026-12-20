import hashlib
import os
import posixpath
import tempfile
import unittest
import uuid
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import fsspec
import torch
import torch.nn as nn
from torch.distributed.checkpoint.stateful import Stateful
from torch_checkpointing.checkpoint_writer import CheckpointWriterConfig
from torch_checkpointing.config import SyncCheckpointSaverConfig
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig

from torchtitan.components.checkpointer import (
    CheckpointManager,
    LR_SCHEDULER,
    MODEL,
    OPTIMIZER,
)
from torchtitan.components.checkpointer.torch_checkpointing import (
    TorchCheckpointingManager,
    _default_backend_config,
)


class _Stateful(Stateful):
    def __init__(self, value: int) -> None:
        self.value = value

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state_dict) -> None:
        self.value = state_dict["value"]


def _local_tree(folder):
    root = Path(folder)
    if not root.exists():
        return {}
    tree = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        for name in dirnames:
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            tree[rel] = "dir"
        for name in filenames:
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            digest = hashlib.sha256((Path(dirpath) / name).read_bytes()).hexdigest()
            tree[rel] = digest
    return tree


def _is_active_top_level(name):
    if name == "exports":
        return True
    if not name.startswith("step-"):
        return False
    suffix = name[len("step-") :]
    return suffix == "0" or (suffix.isdigit() and not suffix.startswith("0"))


class CheckpointRollbackVerifierTest(unittest.TestCase):
    BACKENDS = (CheckpointManager, TorchCheckpointingManager)

    @contextmanager
    def _manager(self, manager_type, folder, **kwargs):
        options = {
            "folder": str(folder),
            "interval": 1,
            "keep_latest_k": 0,
            "initial_load_model_only": False,
            "last_save_model_only": False,
        }
        options.update(kwargs)
        config = manager_type.Config(**options)
        backend_kwargs = (
            {"storage_config": LocalFileSystemStorageConfig(use_direct_io=False)}
            if manager_type is TorchCheckpointingManager
            else {}
        )
        manager = config.build(
            model_parts=[nn.Linear(2, 2, bias=False)],
            optimizers=_Stateful(-1),
            lr_schedulers=_Stateful(-1),
            ema=None,
            extra_states={"train_state": _Stateful(-1)},
            sd_adapter=None,
            **backend_kwargs,
        )
        try:
            yield manager
        finally:
            manager.close()

    def _save_at(self, manager, step):
        model = manager.states[MODEL].model[0]
        with torch.no_grad():
            model.weight.fill_(step)
        for key in (OPTIMIZER, LR_SCHEDULER, "train_state"):
            manager.states[key].value = step
        if isinstance(manager, CheckpointManager):
            self.assertTrue(manager.save(step))
        else:
            # Synchronous CPU preparation avoids the async manager's pinned staging.
            writer = _default_backend_config(
                SyncCheckpointSaverConfig(writer_config=CheckpointWriterConfig()),
                storage_config=LocalFileSystemStorageConfig(use_direct_io=False),
            ).build()
            try:
                writer.save(
                    str(Path(manager.folder) / f"step-{step}"),
                    # Plain CPU payloads exercise selection, not distributed resharding.
                    {key: value.state_dict() for key, value in manager.states.items()},
                )
            finally:
                writer.close()

    def _assert_loaded_step(self, manager, step):
        for key in (OPTIMIZER, LR_SCHEDULER, "train_state"):
            self.assertEqual(step, manager.states[key].value, msg=key)
        torch.testing.assert_close(
            manager.states[MODEL].model[0].weight,
            torch.full((2, 2), float(step)),
            rtol=0,
            atol=0,
        )

    def _assert_sentinel_state(self, manager, value):
        for key in (OPTIMIZER, LR_SCHEDULER, "train_state"):
            self.assertEqual(value, manager.states[key].value, msg=key)
        torch.testing.assert_close(
            manager.states[MODEL].model[0].weight,
            torch.full((2, 2), float(value)),
            rtol=0,
            atol=0,
        )

    def _set_sentinel_state(self, manager, value=-99):
        with torch.no_grad():
            manager.states[MODEL].model[0].weight.fill_(value)
        for key in (OPTIMIZER, LR_SCHEDULER, "train_state"):
            manager.states[key].value = value

    def _snapshot(self, folder):
        return _local_tree(folder)

    def _remote(self, folder):
        class Remote:
            def __init__(self, uri):
                self.fs, root = fsspec.core.url_to_fs(uri)
                self.root = root.rstrip("/")

            def join(self, name):
                return posixpath.join(self.root, name)

            def exists(self, name):
                return self.fs.exists(self.join(name))

            def tree(self):
                files = {}
                for path in self.fs.find(self.root):
                    if self.fs.isdir(path):
                        continue
                    rel = path[len(self.root) :].lstrip("/")
                    with self.fs.open(path, "rb") as handle:
                        files[rel] = hashlib.sha256(handle.read()).hexdigest()
                return files

            def cleanup(self):
                parent = posixpath.dirname(self.root.rstrip("/"))
                if parent:
                    self.fs.rm(parent, recursive=True)

        return Remote(folder)

    def _assert_archived_bytes_present(self, tree, expected_hashes):
        archived = {
            digest
            for rel, digest in tree.items()
            if digest != "dir"
            and not _is_active_top_level(rel.split("/", 1)[0])
        }
        missing = sorted(set(expected_hashes) - archived)
        self.assertFalse(
            missing,
            msg=(
                "newer checkpoint bytes must be preserved byte-for-byte outside "
                f"active step-N/export paths; missing hashes: {missing}"
            ),
        )

    def _assert_archive_absent_from_active(self, tree, step):
        self.assertFalse(
            any(
                rel.split("/", 1)[0] == f"step-{step}"
                for rel in tree
            ),
            msg=f"step-{step} must not remain in the active checkpoint namespace",
        )

    def test_rollback_archives_newer_checkpoints_and_skips_them_on_restart(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as manager:
                    for step in (2, 6):
                        self._save_at(manager, step)
                    old_step6 = {
                        digest
                        for rel, digest in self._snapshot(folder).items()
                        if rel.startswith("step-6/") and digest != "dir"
                    }
                    self.assertTrue(old_step6)

                    self._set_sentinel_state(manager)
                    self.assertTrue(manager.load(2))
                    self._assert_loaded_step(manager, 2)
                    self.assertFalse((folder / "step-6").exists())
                    tree = self._snapshot(folder)
                    self._assert_archived_bytes_present(tree, old_step6)

                    # Automatic restart ignores the archived step-6.
                    self._set_sentinel_state(manager)
                    self.assertTrue(manager.load(-1))
                    self._assert_loaded_step(manager, 2)

                    # Reusing step 6 in the new run must not overwrite the archive.
                    self._save_at(manager, 6)
                    self.assertTrue((folder / "step-6").is_dir())
                    self._assert_archived_bytes_present(
                        self._snapshot(folder), old_step6
                    )
                    self._set_sentinel_state(manager)
                    self.assertTrue(manager.load(-1))
                    self._assert_loaded_step(manager, 6)

    def test_rollback_archives_incomplete_and_staging_entries(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as manager:
                    for step in (2, 6):
                        self._save_at(manager, step)
                    marker = uuid.uuid4().hex.encode()
                    (folder / "step-8").mkdir()
                    (folder / "step-8" / "marker").write_bytes(marker)
                    staging_marker = uuid.uuid4().hex.encode()
                    if backend is TorchCheckpointingManager:
                        (folder / "tmp_step-9").mkdir()
                        (folder / "tmp_step-9" / "marker").write_bytes(
                            staging_marker
                        )
                    # Exports and non-canonical names are not active steps.
                    (folder / "exports" / "step-10").mkdir(parents=True)
                    (folder / "exports" / "step-10" / "marker").write_bytes(
                        b"export"
                    )
                    (folder / "step-11.partial").mkdir()
                    (folder / "step-11.partial" / "marker").write_bytes(b"partial")

                    old_step6 = {
                        digest
                        for rel, digest in self._snapshot(folder).items()
                        if rel.startswith("step-6/") and digest != "dir"
                    }
                    self.assertTrue(manager.load(2))
                    self._assert_loaded_step(manager, 2)
                    tree = self._snapshot(folder)
                    self._assert_archive_absent_from_active(tree, 6)
                    self._assert_archive_absent_from_active(tree, 8)
                    self.assertFalse((folder / "step-8").exists())
                    if backend is TorchCheckpointingManager:
                        self.assertFalse((folder / "tmp_step-9").exists())
                    # The export and partial directory stay where they were.
                    self.assertTrue((folder / "exports" / "step-10" / "marker").is_file())
                    self.assertTrue((folder / "step-11.partial" / "marker").is_file())
                    expected = set(old_step6)
                    expected.add(hashlib.sha256(marker).hexdigest())
                    if backend is TorchCheckpointingManager:
                        expected.add(hashlib.sha256(staging_marker).hexdigest())
                    self._assert_archived_bytes_present(tree, expected)

    def test_repeated_rollback_preserves_each_archived_generation(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as manager:
                    self._save_at(manager, 2)
                    self._save_at(manager, 6)
                    first = {
                        digest
                        for rel, digest in self._snapshot(folder).items()
                        if rel.startswith("step-6/") and digest != "dir"
                    }
                    self.assertTrue(manager.load(2))
                    self._assert_loaded_step(manager, 2)

                    self._save_at(manager, 60)
                    # _save_at writes to the requested active step path; rename
                    # 60 -> 6 for the second rollback collision check.
                    os.rename(folder / "step-60", folder / "step-6")
                    second = {
                        digest
                        for rel, digest in self._snapshot(folder).items()
                        if rel.startswith("step-6/") and digest != "dir"
                    }
                    self.assertTrue(first - second)
                    self.assertTrue(manager.load(2))
                    self._assert_loaded_step(manager, 2)
                    tree = self._snapshot(folder)
                    self._assert_archived_bytes_present(tree, first)
                    self._assert_archived_bytes_present(tree, second)

                    self._set_sentinel_state(manager)
                    self.assertTrue(manager.load(-1))
                    self._assert_loaded_step(manager, 2)
                    self._save_at(manager, 4)
                    self._set_sentinel_state(manager)
                    self.assertTrue(manager.load(-1))
                    self._assert_loaded_step(manager, 4)

    def test_two_rank_rollback(self):
        with tempfile.TemporaryDirectory() as root:
            torch.multiprocessing.spawn(_rollback_worker, args=(root,), nprocs=2)
            for rank in range(2):
                self.assertTrue((Path(root) / f"done-{rank}").exists())

    def test_retention_after_rollback(self):
        for backend in self.BACKENDS:
            with self.subTest(backend=backend.__name__), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as writer:
                    for step in (1, 2, 6):
                        self._save_at(writer, step)
                archived = self._snapshot(folder / "step-6")
                with self._manager(backend, folder, keep_latest_k=2) as manager:
                    self.assertTrue(manager.load(2))
                    self._assert_loaded_step(manager, 2)
                    self.assertFalse((folder / "step-6").exists())
                    self._set_sentinel_state(manager, 66)
                    # The full final save uses the real synchronous CPU writer.
                    with mock.patch("torch.distributed.get_rank", return_value=0):
                        self.assertTrue(manager.save(6, last_step=True))
                self.assertFalse((folder / "step-1").exists())
                self.assertTrue((folder / "step-2").is_dir())
                self.assertTrue((folder / "step-6").is_dir())
                self._assert_archived_bytes_present(
                    self._snapshot(folder), set(archived.values()) - {"dir"}
                )
                with self._manager(backend, folder) as reader:
                    self.assertTrue(reader.load(-1))
                    self._assert_loaded_step(reader, 66)

    def test_failed_explicit_load_does_not_archive(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as manager:
                    with self.assertRaises(FileNotFoundError):
                        manager.load(2)
                    self.assertFalse(folder.exists())
                    self._save_at(manager, 6)
                    before = self._snapshot(folder)
                    with self.assertRaises(FileNotFoundError):
                        manager.load(2)
                    self.assertEqual(before, self._snapshot(folder))

                    (folder / "step-2").mkdir()
                    before = self._snapshot(folder)
                    with self.assertRaises(ValueError):
                        manager.load(2)
                    self.assertEqual(before, self._snapshot(folder))
                    self.assertTrue((folder / "step-6").is_dir())

    def test_load_only_does_not_archive(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as writer:
                    for step in (2, 6):
                        self._save_at(writer, step)
                before = self._snapshot(folder)
                with self._manager(backend, folder, load_only=True) as reader:
                    self.assertTrue(reader.load(2))
                    self._assert_loaded_step(reader, 2)
                    self.assertFalse(reader.save(3))
                self.assertEqual(before, self._snapshot(folder))

    def test_latest_explicit_and_automatic_resume_still_load(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as manager:
                    for step in (2, 6):
                        self._save_at(manager, step)
                    before = self._snapshot(folder)
                    for step in (6, -1):
                        self._set_sentinel_state(manager)
                        self.assertTrue(manager.load(step))
                        self._assert_loaded_step(manager, 6)
                    self.assertEqual(before, self._snapshot(folder))

    def test_remote_dcp_rollback_archives_with_fsspec(self):
        folder = f"memory://torchtitan-rollback-{uuid.uuid4().hex}/checkpoint"
        remote = self._remote(folder)
        try:
            with self._manager(CheckpointManager, folder) as manager:
                for step in (2, 6):
                    self._save_at(manager, step)
                old_step6 = {
                    digest
                    for rel, digest in remote.tree().items()
                    if rel.startswith("step-6/")
                }
                self.assertTrue(old_step6)
                self.assertTrue(manager.load(2))
                self._assert_loaded_step(manager, 2)
                self.assertFalse(remote.exists("step-6"))
                self._assert_archived_bytes_present(remote.tree(), old_step6)

                archived = [
                    posixpath.dirname(rel) for rel in remote.tree()
                    if rel.endswith("/.metadata")
                    and not _is_active_top_level(rel.split("/", 1)[0])
                ]
                self.assertEqual(len(archived), 1)
                with self._manager(
                    CheckpointManager, folder + "-fresh",
                    initial_load_path=posixpath.join(folder, archived[0]),
                ) as reader:
                    self.assertTrue(reader.load())
                    self._assert_loaded_step(reader, 6)
                self._set_sentinel_state(manager)
                self.assertTrue(manager.load(-1))
                self._assert_loaded_step(manager, 2)
                self._save_at(manager, 6)
                self._assert_archived_bytes_present(
                    remote.tree(), old_step6
                )
                self._set_sentinel_state(manager)
                self.assertTrue(manager.load(-1))
                self._assert_loaded_step(manager, 6)
        finally:
            remote.cleanup()

    def test_retention_protects_current_and_future_entries(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "checkpoint"
                with self._manager(backend, folder) as writer:
                    for step in (1, 2, 8):
                        self._save_at(writer, step)
                (folder / "step-9").mkdir()
                (folder / "step-9" / "marker").write_bytes(b"incomplete future")
                if backend is TorchCheckpointingManager:
                    (folder / "tmp_step-10").mkdir()
                    (folder / "tmp_step-10" / "marker").write_bytes(b"staging future")
                step8_before = {
                    rel: digest
                    for rel, digest in self._snapshot(folder).items()
                    if rel.startswith("step-8/")
                }

                with self._manager(backend, folder, keep_latest_k=2) as manager:
                    if backend is CheckpointManager:
                        with mock.patch(
                            "torch.distributed.get_rank", return_value=0
                        ):
                            self._save_at(manager, 4)
                    else:
                        future = Future()
                        future.set_result(None)
                        with mock.patch(
                            "torch.distributed.get_rank", return_value=0
                        ), mock.patch.object(
                            manager._manager, "save", return_value=future
                        ):
                            self.assertTrue(manager.save(4))

                self.assertFalse((folder / "step-1").exists())
                self.assertTrue((folder / "step-2").is_dir())
                if backend is CheckpointManager:
                    self.assertTrue((folder / "step-4").is_dir())
                self.assertTrue((folder / "step-8").is_dir())
                self.assertEqual(
                    step8_before,
                    {
                        rel: digest
                        for rel, digest in self._snapshot(folder).items()
                        if rel.startswith("step-8/")
                    },
                )
                self.assertTrue((folder / "step-9").is_dir())
                if backend is TorchCheckpointingManager:
                    self.assertTrue((folder / "tmp_step-10").is_dir())

    def test_fresh_folder_initial_load_then_restart_uses_new_run(self):
        for backend in self.BACKENDS:
            with self.subTest(
                backend=backend.__name__
            ), tempfile.TemporaryDirectory() as root:
                old_folder = Path(root) / "old"
                new_folder = Path(root) / "new"
                with self._manager(backend, old_folder) as writer:
                    for step in (2, 6):
                        self._save_at(writer, step)
                before = self._snapshot(old_folder)
                initial = str(old_folder / "step-2")
                with self._manager(
                    backend, new_folder, initial_load_path=initial
                ) as manager:
                    self.assertTrue(manager.load())
                    self._assert_loaded_step(manager, 2)
                    self._save_at(manager, 4)
                with self._manager(
                    backend, new_folder, initial_load_path=initial
                ) as restarted:
                    self.assertTrue(restarted.load())
                    self._assert_loaded_step(restarted, 4)
                with self._manager(backend, new_folder) as restarted:
                    self.assertTrue(restarted.load())
                    self._assert_loaded_step(restarted, 4)
                self.assertEqual(before, self._snapshot(old_folder))


def _rollback_worker(rank, root):
    from datetime import timedelta

    dist = torch.distributed
    dist.init_process_group(
        "gloo", init_method=(Path(root) / "store").as_uri(), rank=rank,
        world_size=2, timeout=timedelta(seconds=60),
    )
    case = CheckpointRollbackVerifierTest()
    folder = Path(root) / "shared"
    try:
        with case._manager(CheckpointManager, folder) as manager:
            for step in (2, 6):
                case._save_at(manager, step)
            before = _local_tree(folder / "step-6")
            dist.barrier()
            case.assertTrue(manager.load(2))
            case._assert_loaded_step(manager, 2)
            case.assertFalse((folder / "step-6").exists())
            case._assert_archived_bytes_present(
                _local_tree(folder), set(before.values()) - {"dir"}
            )
            dist.barrier()
            # A read-only shared directory prevents any rank moving step 7.
            if rank == 0:
                (folder / "step-7").mkdir()
                (folder / "step-7" / "marker").write_bytes(b"pending")
                folder.chmod(0o555)
            dist.barrier()
            case._set_sentinel_state(manager)
            with case.assertRaises(Exception):
                manager.load(2)
            case._assert_sentinel_state(manager, -99)
            dist.barrier()
        (Path(root) / f"done-{rank}").touch()
    finally:
        if rank == 0 and folder.exists():
            folder.chmod(0o755)
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
