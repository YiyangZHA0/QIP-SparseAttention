"""Check and time CPU QPE sampling on precomputed, normalized inner products.

Run .venv/bin/python scripts/check_qip.py after scripts/build_qip.py.
The benchmark excludes tensor preparation, seeding, input dot products and
attention. Matching seeded trials cover the tested inputs and seeds.
Rounding may change other samples. The upstream implementation in both
builds uses 2*sample_times+1 shots and modifies its input in place.
"""
import json
import math
import platform
from statistics import median
import sys
from time import perf_counter_ns

from local_build import BUILD, ROOT, check_venv
import sysconfig

check_venv()
for name in ("torch_qip", "torch_qip_fast"):
    extension = BUILD / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    if not extension.is_file() or extension.is_symlink():
        raise SystemExit(f"Missing local extension {extension.name}. Run scripts/build_qip.py first.")
sys.path.insert(0, str(BUILD))

import torch
import torch_qip
import torch_qip_fast

OUTPUT = ROOT / "results/qip_bench.local.json"
SEED = 1923
REPEATS = 5
MODULES = (torch_qip, torch_qip_fast)


def boundaries(t):
    # Include end points, zero, slight overflow, phase grid points and midpoints.
    n = 2**t
    phase = torch.arange(n + 1, dtype=torch.float64) * (math.pi / n)
    grid = torch.cat((torch.tensor([-1., 0., 1.]), -torch.cos(phase).float()))
    return torch.cat((grid, grid.nextafter(torch.full_like(grid, -torch.inf)),
                      grid.nextafter(torch.full_like(grid, torch.inf))))


def run(module, x, t, shots, mode, seed):
    sample_times = (shots - 1) // 2
    arg = x.clone()
    module.set_seed(seed)
    start = perf_counter_ns()
    result = module.qip(arg, t, sample_times, mode)
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    assert result.data_ptr() == arg.data_ptr() and result.shape == x.shape
    assert result.dtype == x.dtype and result.isfinite().all()
    return result, elapsed_ms, module.myrand()


def measure(x, t, shots, mode):
    timings = [[], []]
    differences = compared = 0
    max_error = 0.
    rng_match = True
    # Warm-up also tests the boundaries. Alternate the timing order every run.
    for trial in range(-1, REPEATS):
        args = boundaries(t) if trial == -1 else x
        pair = {}
        for i in ([0, 1] if trial % 2 == 0 else [1, 0]):
            y, ms, next_random = run(MODULES[i], args, t, shots, mode, SEED + trial)
            pair[i] = (y, next_random)
            if trial >= 0:
                timings[i].append(ms)
        a, b = pair[0][0], pair[1][0]
        rng_match &= pair[0][1] == pair[1][1]
        compared += args.numel()
        differences += (a.view(torch.int32) != b.view(torch.int32)).sum().item()
        max_error = max(max_error, (a - b).abs().max().item())
    old, fast = map(median, timings)
    return dict(t=t, shots=shots, sample_times=(shots - 1) // 2, mode=mode,
                compared=compared, bitwise_mismatches=differences, max_abs_error=max_error,
                rng_next_draw_equal=rng_match, original_median_ms=old, fast_median_ms=fast,
                speedup=old / fast, original_ms=timings[0], fast_ms=timings[1])


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(SEED)
    x = torch.rand((128, 128), generator=generator, dtype=torch.float32) * 2 - 1
    rows = []
    for t in (6, 8):
        for shots in (1, 3, 7):
            for mode in ("mode", "avg"):
                row = measure(x, t, shots, mode)
                rows.append(row)
                print(f"t={t} r={shots} {mode:4} {row['original_median_ms']:.3f} -> "
                      f"{row['fast_median_ms']:.3f} ms, {row['speedup']:.2f}x, "
                      f"{row['bitwise_mismatches']} differences", flush=True)
    report = dict(
        scope="CPU QPE sampling only, excluding dot products, cloning, seeding and attention",
        platform=platform.platform(), python=sys.version.split()[0], torch=torch.__version__,
        threads=torch.get_num_threads(), dtype=str(x.dtype), input="uniform [-1,1)",
        seed=SEED, elements_per_timed_call=x.numel(), timed_repeats=REPEATS,
        checks="one untimed boundary vector plus all timed outputs per row",
        compared=sum(row["compared"] for row in rows),
        bitwise_mismatches=sum(row["bitwise_mismatches"] for row in rows),
        rng_next_draw_equal=all(row["rng_next_draw_equal"] for row in rows), rows=rows)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    if report["bitwise_mismatches"] or not report["rng_next_draw_equal"]:
        sys.exit("Mismatch, inspect results/qip_bench.local.json")


if __name__ == "__main__":
    main()
