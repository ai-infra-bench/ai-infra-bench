# Make in-place checkpoint rollback and retention safe

TorchTitan can resume from an explicit `step-N` with `--resume-step K` (which sets `checkpointer.load_step = K`), then keep saving into the same output checkpoint folder. Loading an older step while newer checkpoint entries remain in that folder mixes runs: later saves can overwrite the abandoned run, a crash can leave a torn checkpoint, and a restart with the default `load_step = -1` can resume the abandoned newer step.

Retention has the symmetrical problem. When a run resumes from an earlier step and saves at step `S`, `keep_latest_k` cleanup can count or queue entries at `S` or later for deletion. Deletes run asynchronously, so a delayed cleanup can remove the checkpoint the new run just wrote or evict older valid checkpoints.

Fix both behaviors for `CheckpointManager` and `TorchCheckpointingManager`.

## Explicit rollback

When `load(step)` is called with an explicit step other than `-1`, saving is enabled (`load_only = False`), and the checkpoint folder contains active entries for steps greater than the requested step, move those entries out of the active step namespace before restoring state.

Active entries comprise:

- canonical `step-N` directories, whether complete or incomplete;
- the backend's in-flight staging directories for newer steps (for example `tmp_step-N` for `TorchCheckpointingManager`).

Model-only exports under `exports/` and non-canonical directory names are not active steps and must remain where they are.

Move the newer entries into an archive under the existing checkpoint folder, in a location that automatic resume and retention never treat as active checkpoints. Preserve their file contents byte-for-byte. A repeated rollback must not overwrite an earlier archive generation, and later saves must be able to reuse those numeric steps in the active namespace without disturbing archived data.

After a rollback, automatic resume (`load_step = -1`) must select the newest active checkpoint from the new run and ignore archived entries. New saves must write active `step-N` paths as usual. The fresh-folder `initial_load_path` workflow must continue to work unchanged.

The requested checkpoint must be validated as a complete checkpoint before anything is moved. A missing checkpoint folder, a missing explicit step, or an incomplete explicit step must keep its existing error type and precedence and leave the checkpoint folder unchanged.

`load_only = True` must continue to allow loading an older completed step for evaluation without archiving or otherwise mutating the checkpoint folder. Automatic resume and explicit loads with no newer active entries must also leave the folder unchanged.

In distributed training, ranks sharing a checkpoint folder must coordinate rollback so that each entry is moved once. All ranks must wait for archiving to finish before restoring state, and an archive failure must stop the load on every rank.

## Retention

When saving at step `S` with `keep_latest_k > 0`, only active entries with steps before `S` may participate in retention counting or abandoned-entry cleanup. Entries at `S` or later, whether valid checkpoints, incomplete directories, or backend staging directories, must not be queued for deletion and must not consume retained slots. Archived rollback entries must never be considered active or purged by retention.

## Backends

The contract applies to both checkpoint managers. `CheckpointManager` must preserve its support for local paths and remote fsspec URIs (for example `memory://` or `gs://`), including moving newer entries into the rollback archive and loading from the resulting archive location on remote storage. The offline environment exercises the shared fsspec path with `memory://`; it does not connect to GCS or test GCS-specific authentication or service behavior.
