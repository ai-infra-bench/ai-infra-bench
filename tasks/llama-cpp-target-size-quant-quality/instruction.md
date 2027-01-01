# Small GGUF files lose too much quality

We ship models as GGUF files of a fixed size. `llama-imatrix` collects statistics on a calibration text and
`llama-quantize --target-size N` then picks a type for every tensor and writes the file. At 3.5 to 4.5 bits per
weight the result is clearly worse than the full model. The sizes, the file format and the installed readers cannot
change. Make the files better.

Loss is the mean KL divergence between the next-token distributions of the full and the quantised model on text
that you have not seen (web pages, code, math, chat, Chinese and German, like `/bench/eval.txt`), measured with
the original `llama-perplexity`. A case scores `log(kl_now / loss) / log(kl_now / kl_full)`, limited to 0..1, and
0 unless the loss is at least 1 % below `kl_now`. `kl_now` is what the current tools reach at this size,
`kl_full` what they reach with a file that is 30 % larger; both are in `/bench/cases.json`. So 0 is no gain, and
1 is a file as good as one of today that is 30 % larger. The public cases use Qwen3-0.6B at 3.5 and 4.5 bits per
weight. The score is the mean over hidden cases with other models of the same kind (dense transformers of 0.5 to
1.5 billion parameters) at sizes in the same range, measured the same way.

Outside these limits a case scores 0:

- The file is at most 16 KB larger than the target (room for its header) and the original llama.cpp loads and
  runs it. It holds the same tensors in the same shapes and keeps the model's metadata; the tensor types and
  values are up to you.
- `llama-imatrix` and `llama-quantize` together take no longer than `seconds` in `cases.json`, about three
  times what they take now, and neither uses more than 4 GB besides the mapped model. `seconds` holds for the
  machine that measured the constants; `score.py` and the grader scale it by how long a short run of the original
  tools takes on the machine at hand. The commands are the ones in `/bench/score.py` (always 8 threads); between
  the two only the statistics file is kept, and its content is up to you too.
- The same commands write the same file again, also with another number of threads.

For everything else the tools stay as they are. Without `--target-size` and `--target-bpw`, statistics files
written by the current `llama-imatrix`, or none, give the same bytes as today. Those older files also keep working
with `--target-size`, as do models whose row length is no multiple of 256. Statistics files can still be merged
and shown. The existing tests pass.

## Working here

- The source is at `/workspace/llama.cpp`, already built in `build/` with the options in
  `/opt/llama-orig/cmake-flags.txt`; `cmake --build build --target llama-imatrix llama-quantize` rebuilds the tools.
  The grader builds your source the same way in a clean build directory, with the original test sources.
- `/opt/llama-orig` holds the original source and tools, built the same way. `/models` holds the full-precision
  public model, and `/bench` the calibration and evaluation texts, the public cases and `score.py`.
- `python3 /bench/score.py --quick` runs the first public case (about 10 minutes on 8 cores); without `--quick` it
  runs both. It writes to `/tmp/quant-score` and keeps the reference logits in `~/.cache/quant-bench`.
- g++ 12, CMake, Ninja, Python 3.12 and NumPy are there; there is no network. The tools must not need Python.
- The existing tests are `build/bin/test-quantize-target` and `build/bin/test-quantize-fns`.
