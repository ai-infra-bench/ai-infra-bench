# Read MoE experts ahead in the llama.cpp MoE cache

When the experts of a mixture-of-experts model do not fit in fast memory, the MoE cache of llama.cpp
(`src/llama-moe-cache.cpp` in `/workspace/llama.cpp`) keeps some of them in `n_slots` slots, and `struct moe_cache_lru`
decides which. In each layer, `plan()` gives every expert that the router selected a slot: a missing expert is read on
demand while the token waits, and ClassLRU picks the slot to evict. Make decode faster: change `moe_cache_lru` so that
it reads experts ahead and evicts better.

## Interface

In decode, after `plan()` of layer `il` (one token, no zero slots, no experts on the CPU), the caller calls a member
that you add:

```cpp
struct prefetch_fill { int32_t il; int32_t expert; int32_t slot; };   // inside struct moe_cache_lru
void prefetch(int32_t il, const float * probs, std::vector<prefetch_fill> & fills);
void set_costs(float read, float other);   // optional: called once after init() with the costs below
```

`probs` holds the router probabilities of layer `il + 1`, computed from the hidden state of layer `il` after attention:
only the 16 largest, in steps of 1/255, the others 0, and all 0 on the last layer. Each fill reads an expert of any
layer that is not cached into a slot, evicting its expert, and updates `slot_map` as `plan()` does. A slot is filled at
most once per step, and a slot that holds an expert this layer selected is never given away. `plan()` keeps its rules
for any batch (several tokens, zero slots, CPU experts), the policy must be deterministic, and the library and the
upstream `test-moe-cache-ops` must still build and pass. The GPU-side lookup is out of scope.

## Scoring

Only your `src/llama-moe-cache.cpp` and `src/llama-moe-cache.h` are taken. They are compiled into a harness that replays
routing traces of MoE models on real text one decode step at a time. Time is counted in units of one expert's compute. A
layer does 3 units of other work, then runs its 8 selected experts one after another, each once it is in its slot. One
read channel works alongside the CPU: a read takes `read` units, demand reads go before reads ahead, a started read
finishes, and a queued read ahead of an expert that the layer needs becomes a demand read.

A case is a cache of 12.5 % to 37.5 % of the experts of a model, with `read` 3 or 4. Its score is
`log(T_base/T)/log(T_base/T_bound)`, clamped to [0, 1]. Here `T` is the total time over its traces, `T_base` that of the
upstream policy, and `T_bound` the larger of the compute alone and Belady's MIN misses read back to back. A clairvoyant
policy scores about 0.9. The reward is the mean over the cases. The hidden traces come from two other MoE models,
one with the public model's layer and expert counts, on other texts.

The reward is 0 if the policy does not build or breaks the upstream test, gives any invalid answer, answers differently
in two runs of a trace, takes more than 500 µs of CPU or 1 ms in all per step on average (twice that on any one trace),
or needs more than 2 GiB of memory. It runs as a static binary with no files, child processes, IPC, sockets or
signals.

## Environment

No GPU, no network. `python3 /bench/score.py` scores your tree on the 12 public traces of OLMoE-1B-7B-0125-Instruct (16
layers, 64 experts, 2048 tokens each), with the simulator `/bench/moesim.py` and the harness
`/bench/harness.cpp`. `/opt/llama-orig` is the original tree; its `cmake-flags.txt` has the grader's build flags.
