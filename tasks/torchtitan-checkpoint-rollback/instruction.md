# Preemption undid my rollback

I found a bad batch after step 1200 and restarted TorchTitan with `--resume-step 800` in the same folder. We saved at 900 and got preempted at 950. The scheduler brought us back at 1200, training on the bad data again.

Can we make that workflow safe with either checkpoint manager? The next restart should follow the run I chose, even if we get interrupted before the first new save. We share the folder across ranks, so if we can't safely set the old run aside, nobody should start restoring.

I can't just delete everything past 800. We sometimes replay the same stretch a few times to compare fixes. I need to be able to load each old version of step 900 directly from somewhere under that folder, even after the current run has gone well past it. Please keep the original files intact, including the remains of interrupted saves. Leave exports and unrelated folders alone.

We use `keep_latest_k` to limit disk usage. Old experiments shouldn't cost us recovery points on the current run. Even when there are leftover writes ahead of us, cleanup mustn't delete paths as we catch up.

This is for resuming training in place. Evaluating an older model, restarting normally or seeding a fresh folder shouldn't rearrange anything. A bad resume request should give the usual error and leave the files alone.

There's one more wrinkle. A checkpoint can look complete until a worker actually tries to read a damaged shard. If a rollback fails halfway through moving checkpoints or during restore, I need all ranks to report failure and the old checkpoints back at their original paths. Once storage is healthy, a normal restart should pick up exactly where it would have before the attempt. I should also be able to retry without cleaning up by hand. Assume the workers stay alive and storage is available for recovery.

We use `CheckpointManager` on local disk and over fsspec. Offline, `memory://` covers the common storage path, not live GCS.
