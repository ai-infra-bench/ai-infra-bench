llama.cpp's CPU backend processes prompts of models quantized with the IQ types (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) barely faster than it generates single tokens: a 512-token prompt runs at about the one-token speed, because the matrix multiplication decodes every weight again for every token. Make batched matrix multiplication with these weight types fast on x86-64 CPUs with AVX2. The code is in `/workspace/llama.cpp`.

The libraries are built with the flags in `/opt/llama-orig/cmake-flags.txt` (AVX2, FMA, F16C, BMI2), and the built libraries must not contain AVX-512, VNNI or AMX instructions: the code has to run on any AVX2 CPU. The public API and the GGUF format stay as they are.

Scoring: hidden models, each with all weight matrices in one IQ type (the token embedding in IQ4_XS), process 512-token prompts with 4 threads on 4 CPUs. A model scores log(t / t_0) / log(t_max / t_0), limited to [0, 1], where t is your build's tokens per second, t_0 is 1.05 times the original code's on the same CPUs (a gain under 5 % counts as none), and t_max is 75 % of the CPUs' int8 multiply-accumulate peak (`/bench/peak.c`: 32 multiply-accumulates per `vpmaddubsw`) divided by the model's multiply-accumulates per token. The reward is the mean over the hidden models.

The reward is 0 if the build fails or if any of these holds:
- a matrix multiplication result (plain or MUL_MAT_ID, 1 to 512 columns, weights in plain or in extra CPU buffers such as repacking ones) is further from the exact product of the decoded weights than 1.25 times the original code's error;
- the logits of a hidden model differ from the original code's by a mean KL divergence above 0.1;
- one token at a time is more than 10 % slower than the original code;
- the peak memory of a model run is above 1.25 times the original code's plus 64 MB.

`/models` holds Qwen3-0.6B as F16, its importance matrix, and IQ2_XXS, IQ3_S and IQ4_XS versions made the same way as the hidden models (its output matrix is the tied embedding). `python3 /bench/score.py` measures your build the way the verifier does, on these models; its docstring says how to build first.
