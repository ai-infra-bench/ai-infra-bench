"""Call the candidate API as the agent user. The parent checks all returned values."""
import json
import sys
from pathlib import Path

import torch

from flash_attn.cute import flash_attn_func
from inputs import inputs


def main():
    output_dir = Path(sys.argv[1])
    for line in sys.stdin:
        message = json.loads(line)
        if "case" in message:
            case = message["case"]
            kwargs = dict(causal=case["causal"], softmax_scale=case["scale"],
                          return_lse=case["want_lse"])
            warm = inputs(case, message["warm_seed"])
            flash_attn_func(*warm, **kwargs)
            torch.cuda.synchronize()
            del warm
            print("FA4 READY", flush=True)
        elif "seeds" in message:
            tensors = [inputs(case, seed) for seed in message["seeds"]]
            torch.cuda.synchronize()
            print("FA4 LOADED", flush=True)
        elif "run" in message:
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            results = [flash_attn_func(*item, **kwargs) for item in tensors]
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - before
            print("FA4 DONE", flush=True)
        elif "rows" in message:
            samples = {}
            rows = torch.tensor(message["rows"], dtype=torch.long, device="cuda")
            for i, (out, lse) in enumerate(results):
                assert out.dtype == torch.bfloat16 and out.shape == tensors[i][0].shape
                samples[f"o{i}"] = out.index_select(1, rows).float().cpu()
                if case["want_lse"]:
                    assert lse.dtype == torch.float32 and tuple(lse.shape) == (
                        case["batch"], case["heads"], case["length"])
                    samples[f"l{i}"] = lse.index_select(2, rows).cpu()
                else:
                    assert lse is None
            print("FA4 SAMPLED", flush=True)
        elif "save" in message:
            for name, sample in samples.items():
                sample.numpy().tofile(output_dir / name)
            del tensors, results, out, lse, samples, sample
            print(f"FA4 SAVED {peak}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
