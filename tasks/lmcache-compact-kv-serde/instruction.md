# A compact storage format for KV cache objects

LMCache keeps KV cache objects in host memory (L1) and writes them to disk or remote storage (L2). A serde can shrink
them on the way out. The best built-in one, `turboquant` with preset `turboquant_4bit_nc`, makes the objects of
Qwen2.5-1.5B-Instruct only 2.7 times smaller. For a fleet that shares long prompts through L2, bytes are the cost. In
`/workspace/lmcache`, add a serde type `compact` in `lmcache/v1/distributed/serde/` that makes these objects as small as
you can.

An object holds the keys and values of 256 tokens, `[2, layers, tokens, hidden]` in BF16, keys with their rotary
embedding applied. The model never changes, so the serde may ship a profile that you fit offline with the model
(`/model`) and the tokenized texts in `/bench/calib.json`; all files you add under `lmcache/` together stay within
8 MiB. Each object is stored and loaded on its own, possibly by another process on another day, which has the payload and
the key but no model and no other objects.

The score is `log(ratio / ratio_turboquant) / log(80 / ratio_turboquant)`, limited to 0..1, over documents like those in
`/bench/dev.json` (articles, chats, code, docs, math, Chinese) that you do not see. It counts only within these limits,
otherwise it is 0:

- The model continues each document for 128 tokens on the loaded cache. Its next-token distributions are no further from
  those on the original cache (mean total variation distance) than with `turboquant_4bit_nc`, about 0.033. If they are,
  the ratio is divided by the excess, and above 1.5 times the score is 0.
- On 8 CPU cores, with one object at a time, loading takes at most 0.2 s and storing at most 0.6 s per object. The
  grader times this from outside the process and scales the limits to its machine's speed.
- Whatever an object contains, no token's keys or values come back with a relative RMS error above 0.7. Odd contents may
  take more space.
- Objects of other models, or of this model with another layout, come back bit for bit. For this model, 1 to 256 tokens
  and FP16, BF16 and FP32 all work.
- A damaged or cut payload makes the load fail; it never yields wrong data. The buffer passed to a load can be longer
  than the payload.
- It works with several workers and end to end through the storage manager with the `fs` adapter, where a file is as
  small as its payload and a file cut short is a miss, as today. The existing tests under `tests/v1/distributed/serde/`
  and `tests/v1/distributed/l2_adapters/` (`fs/`, `mock/`, `test_fs_integrity.py`, `test_serde_wrapper.py`) still pass.

## Working here

- There is no GPU and no network: everything runs and is judged on the CPU, with 8 cores and 16 GB of memory.
  `turboquant` itself needs a GPU, so its numbers are constants in `/bench/score.py`.
- `python3 /bench/score.py` prints the score for 16 of the public documents in a few minutes (the first run also
  computes the original caches and keeps them in `~/.cache/kv-score`); `--all` takes all 40.
- Python 3.12, PyTorch 2.9.1, Transformers and Numba are installed; nothing else can be installed. Only Python and data
  files under `lmcache/` count: the native extension is already built and is not rebuilt, and compiled files you add are
  dropped.
