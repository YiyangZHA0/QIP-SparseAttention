"""Standalone comparison on synthetic data. Run with python -m benchmarks.smoke."""
from statistics import median
from time import perf_counter

import torch

from qip_sparse_attention import compact


def main():
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
        device = "cpu"
    else:
        device = "cuda"
    rng = torch.Generator(device=device).manual_seed(49)
    keys, values = torch.randn((2, 3, 4031, 128), generator=rng, device=device).bfloat16()
    q = torch.randn((3, 8, 128), generator=rng, device=device).bfloat16()
    print("Synthetic inputs, 3 groups, 4031 positions, 128 dimensions,", device)
    for arm in ("CC", "CQ", "QQ", "CA"):
        def run(backend):
            return compact(keys, values, q, 1.5, arm, seed=71, backend=backend)
        gold = run("torch")
        out = run("auto")
        assert all(torch.equal(a,b) for a,b in zip(gold[:4],out[:4])) and gold[4]==out[4]
        times = []
        for _ in range(5):
            if device=="cuda":
                torch.cuda.synchronize()
            t = perf_counter()
            run("auto")
            if device=="cuda":
                torch.cuda.synchronize()
            times.append((perf_counter()-t)*1000)
        print(f"{arm}  {out[0].shape[1]} positions, {median(times):.2f} ms incl. calibration")


if __name__ == "__main__":
    main()
