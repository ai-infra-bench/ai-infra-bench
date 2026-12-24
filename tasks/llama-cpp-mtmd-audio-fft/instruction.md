# Shared audio FFT optimization and bit-exact contract

`mtmd_audio_fft` and `mtmd_audio_ifft` in `tools/mtmd/mtmd-audio.{h,cpp}` sit on the CPU hot path for multimodal audio encoders and streaming iSTFT synthesizers. The current recursive Cooley–Tukey implementation copies sub-arrays on every split, requires caller-allocated scratch inside the input buffer (`2 * N` floats for `fft`, `8 * N` floats for `ifft`), and falls back to an unbatched modulo-indexed DFT for odd factors.

## Required Contract

Update the public API in `tools/mtmd/mtmd-audio.h` and its implementation in `tools/mtmd/mtmd-audio.cpp` so that:

1. **Read-only exact-sized input:** Both `mtmd_audio_fft` and `mtmd_audio_ifft` take `const float * in` instead of `float * in`. `mtmd_audio_fft` may read only `in[0 .. N-1]` and `mtmd_audio_ifft` may read only `in[0 .. 2*N-1]`, with no mutation and no overread. `out` continues to provide `8 * N` floats (interleaved complex output in `out[0 .. 2*N-1]`, remaining `6 * N` floats available as scratch). `cache` remains `const mtmd_audio_cache &` and unmodified.
2. **Caller scratch reduction:** Shrink `ifft_in` from `8 * n_fft` floats to `2 * n_fft` floats in both `mtmd_audio_zonos3_synth` and `mtmd_audio_streaming_istft`.
3. **Zero heap allocation:** Neither `mtmd_audio_fft` nor `mtmd_audio_ifft` may allocate heap memory (`malloc`, `calloc`, `realloc`, `operator new`, etc.) during a transform.
4. **Bit-exactness:** For all `N >= 1` (powers of two, primes, odd composites, and mixed-radix sizes) and all finite inputs (including subnormals and zeros), `out[0 .. 2*N-1]` must match the baseline output bit-for-bit (`0` ULPs on every non-zero value; `+0.0` and `-0.0` treated as equivalent) when compiled with standard IEEE-754 flags (`-O3 -DNDEBUG -std=c++17 -ffp-contract=off`, no `-ffast-math` or fast-math pragmas).
5. **Performance:** Single-threaded median speedup over the baseline (interleaved `>= 300 ms` rounds over rotating distinct inputs, gated on both wall-clock and process CPU time) must meet all floors below:

| Call | `N` | Min speedup |
| --- | ---: | ---: |
| `fft` | `256` | `2.10x` |
| `ifft` | `256` | `2.00x` |
| `fft` | `400` | `2.65x` |
| `fft` | `512` | `2.10x` |
| `ifft` | `512` | `2.00x` |
| `ifft` | `736` | `2.55x` |
| `ifft` | `1280` | `1.70x` |
| `fft` | `1920` | `2.35x` |
| `ifft` | `2048` | `1.90x` |
| `ifft` | `2208` | `3.20x` |

Only `tools/mtmd/mtmd-audio.h` and `tools/mtmd/mtmd-audio.cpp` are evaluated; edits to other files are ignored.
