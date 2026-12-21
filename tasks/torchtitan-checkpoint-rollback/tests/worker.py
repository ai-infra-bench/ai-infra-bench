"""Unprivileged operations for one checkpoint process. No test runner or verdicts."""
import hashlib
import json
import os
import sys
from concurrent.futures import Future
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from unittest import mock

# Reserve the stdout pipe for observations, including when dependencies use C stdout.
output = os.fdopen(os.dup(1), 'w')
os.dup2(2, 1)
sys.path.append(sys.argv[1])

import fsspec
import torch
from torch.distributed.checkpoint import CheckpointException
from torch.distributed.checkpoint.stateful import Stateful
from torch_checkpointing.checkpoint_writer import CheckpointWriterConfig
from torch_checkpointing.config import SyncCheckpointSaverConfig
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from torchtitan.components.checkpointer import CheckpointManager, LR_SCHEDULER, MODEL, OPTIMIZER
from torchtitan.components.checkpointer.torch_checkpointing import (
    TorchCheckpointingManager, _default_backend_config,
)


class Scalar(Stateful):
    def __init__(self):
        self.value = -1

    def state_dict(self):
        return {'value': self.value}

    def load_state_dict(self, state_dict):
        self.value = state_dict['value']


managers = {}
scalars = (OPTIMIZER, LR_SCHEDULER, 'train_state')


def create(key, backend, options):
    cls = CheckpointManager if backend == 'dcp' else TorchCheckpointingManager
    kwargs = {} if backend == 'dcp' else {'storage_config': LocalFileSystemStorageConfig(use_direct_io=False)}
    managers[key] = cls.Config(**options).build(
        model_parts=[torch.nn.Linear(2, 2, bias=False)], optimizers=Scalar(),
        lr_schedulers=Scalar(), ema=None, extra_states={'train_state': Scalar()},
        sd_adapter=None, **kwargs,
    )


def fill(manager, value):
    with torch.no_grad():
        manager.states[MODEL].model[0].weight.fill_(value)
    for key in scalars:
        manager.states[key].value = value


def save(key, step, value=None, prepare=False, last=False, mock_rank=False, pending=False):
    manager = managers[key]
    if value is not None:
        fill(manager, value)
    if prepare:
        # CPU fixture preparation avoids the async backend's pinned staging.
        writer = _default_backend_config(
            SyncCheckpointSaverConfig(writer_config=CheckpointWriterConfig()),
            storage_config=LocalFileSystemStorageConfig(use_direct_io=False),
        ).build()
        try:
            writer.save(str(Path(manager.folder) / f'step-{step}'),
                        {k: v.state_dict() for k, v in manager.states.items()})
        finally:
            writer.close()
        return
    with ExitStack() as stack:
        if mock_rank:
            stack.enter_context(mock.patch('torch.distributed.get_rank', return_value=0))
        if pending:
            future = Future()
            future.set_result(None)
            stack.enter_context(mock.patch.object(manager._manager, 'save', return_value=future))
        return manager.save(step, last_step=last)


def load(key, step=None, sentinel=None, interrupt=(), reject=False):
    manager = managers[key]
    model = manager.states[MODEL].model[0]
    if sentinel is not None:
        fill(manager, sentinel)
    paths = list(map(Path, interrupt))
    faults = []

    def wrap(operation):
        def move(src, dst, *args, **kwargs):
            if not faults and Path(src) in paths and any(not p.exists() for p in paths):
                faults.append('move')
                raise OSError('temporary storage failure')
            return operation(src, dst, *args, **kwargs)
        return move

    def reject_weights(module, incompatible_keys):
        faults.append('weights')
        raise ValueError('incompatible model state on this worker')

    result = error = None
    with ExitStack() as stack:
        if reject:
            stack.callback(model.register_load_state_dict_post_hook(reject_weights).remove)
        if paths:
            for name in ('rename', 'replace'):
                stack.enter_context(mock.patch.object(os, name, wrap(getattr(os, name))))
        try:
            result = manager.load() if step is None else manager.load(step)
        except (Exception, CheckpointException) as exc:
            error = [cls.__name__ for cls in type(exc).__mro__]
            print(type(exc).__name__, str(exc)[:500], file=sys.stderr)
    weight = manager.states[MODEL].model[0].weight
    return dict(result=result, error=error, faults=faults,
                values=[manager.states[k].value for k in scalars],
                weights=weight.detach().tolist(), dtype=str(weight.dtype), device=str(weight.device))


def remote_tree(folder):
    fs, root = fsspec.core.url_to_fs(folder)
    return {path[len(root):].lstrip('/'): hashlib.sha256(fs.cat_file(path)).hexdigest()
            for path in fs.find(root) if not fs.isdir(path)}


def exists(path):
    fs, name = fsspec.core.url_to_fs(path)
    return fs.exists(name)


def corrupt(pattern):
    global damaged
    fs, name = fsspec.core.url_to_fs(pattern)
    shards = fs.glob(name)
    if shards:
        path = max(shards, key=fs.size)
        payload = fs.cat_file(path)
        damaged = fs, path, payload
        fs.pipe_file(path, payload[:1])
        return path


def repair():
    fs, path, payload = damaged
    fs.pipe_file(path, payload)


def marker(path, data):
    Path(path).mkdir(parents=True)
    if data is not None:
        (Path(path) / 'marker').write_text(data)


def group(rank, store):
    torch.distributed.init_process_group('gloo', init_method=Path(store).as_uri(),
                                         rank=rank, world_size=2, timeout=timedelta(seconds=60))


operations = {
    'create': create, 'close': lambda key: managers.pop(key).close(),
    'save': save, 'load': load, 'remote_tree': remote_tree, 'exists': exists,
    'corrupt': corrupt, 'repair': repair, 'marker': marker, 'rename': os.rename,
    'chmod': os.chmod, 'group': group, 'destroy': torch.distributed.destroy_process_group,
    'stop': lambda: None,
}

if __name__ == '__main__':
    for line in sys.stdin:
        nonce, operation, args, kwargs = json.loads(line)
        observation = operations[operation](*args, **kwargs)
        print(json.dumps([nonce, observation], allow_nan=False), file=output, flush=True)
        if operation == 'stop':
            break
