We batch small matrices from parameter groups before calling muon_update. Fuse the five-step zeropower_via_newtonschulz5 path in muon.py into one CUDA kernel launch per batch on Hopper. Cover contiguous BF16 [batch, rows, columns] tensors with batch sizes 1 through 4096 and matrix shapes 32×32, 64×64, 64×128, 128×64 and 256×256. Return a new BF16 tensor without changing the input and keep all intermediate matrices on chip. The 256×256 case models larger square parameter blocks. A kernel may use thread block clusters and distributed shared memory. After warm-up CUDA Graph capture must contain one kernel and replay correctly when the input changes.

Use the existing quintic coefficients and multiplication order. Normalize each matrix independently. For reproducible rounding near rank one, the reference divides G.float() by (G.double().norm(dim=(-2, -1), keepdim=True).float() + 1e-7) in FP32 and casts the quotient to BF16. Use BF16 operands and FP32 dot-product accumulation. Return the original orientation. Match the PyTorch iteration to within 5% relative Frobenius error per matrix, including rank-deficient inputs, outer products rounded to BF16 and differently scaled gradients. Map zero to zero.

Also fuse the entire muon_update call for those same batches and five steps. A warmed eager call and one replay of a captured call must each issue exactly one CUDA kernel, for both public functions. Allocate only a fresh BF16 result. Count peak live bytes requested from the PyTorch allocator, excluding allocator rounding and graph setup. Do not use global workspace for intermediate matrices. Hold earlier outputs unchanged when later calls use the same shape.

For muon_update, grad and momentum are distinct contiguous BF16 tensors on the same device. Use the existing in-place BF16 torch.lerp semantics for beta values from 0.5 to 0.99. First update momentum with weight 1 - beta. For Nesterov, update grad in place by interpolating toward the new momentum with weight beta. Otherwise leave grad intact and orthogonalize the new momentum. Both states must match the original in-place operations exactly. Apply the normalization and iteration above to the selected BF16 state and multiply the resulting BF16 matrix by sqrt(max(1, rows / columns)). Return a fresh result within the same 5% per-matrix tolerance. Replaying the graph must use the current gradient and advance the live momentum.

Existing CPU calls, ordinary 2D inputs and other iteration counts must still work.

Optimize graph replay throughput of zeropower_via_newtonschulz5 on dense BF16 gradients. Correctness, launch count, state updates and workspace limits are mandatory for any credit. The baseline is a CUDA Graph of the unfused PyTorch expression above on the same GPU, using X = X.mT for tall inputs and five iterations of A = X @ X.mT, B = -4.7750 * A + (2.0315 * A) @ A, X = 3.4445 * X + B @ X. Use the ratio r of baseline to candidate median time per matrix batch. Cap the baseline median at the indicated time per batch so a stalled baseline cannot inflate credit. Leave the candidate time uncapped. For each regime score clamp(log(r / floor) / log(ceiling / floor), 0, 1) and average the six scores equally.

| Batch | Rows × columns | Calls per group | Floor | Ceiling | Baseline cap (µs) |
|---:|---|---:|---:|---:|---:|
| 4096 | 32 × 32 | 32 | 1× | 24× | 700 |
| 2048 | 64 × 64 | 32 | 4× | 24× | 1200 |
| 1024 | 64 × 128 | 16 | 3× | 14× | 900 |
| 1024 | 128 × 64 | 16 | 3× | 14× | 1100 |
| 128 | 256 × 256 | 4 | 0.25× | 1.25× | 1250 |
| 256 | 256 × 256 | 4 | 0.25× | 1.25× | 2900 |

Use seven warm groups, with synchronized wall time including replay dispatch and completion notification. The PyTorch baseline replays one resident graph. The candidate replays one graph per independent input, using new values each group and retaining all outputs. Exclude compilation, capture, input setup and validation. Large matrices have a lower target because the fused path must keep all intermediates on chip even when the PyTorch baseline can use global memory.

The verifier times a fixed BF16 matrix multiplication on the same GPU before and after the performance measurements. If the slower probe takes more than 1.15 times as long as the faster probe, the verifier discards the timing round and retries with fresh inputs. Three unstable rounds earn zero. Probe times do not enter the score.
