"""Verify the stored inputs and timing arithmetic with the Python standard library."""
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "reference/qip_cvpr24/src/torch_qip.cpp": "f0b2523f3d20431e79630ada03c736ae8b355df04f2c04968221347e5a68cfd1",
    "reference/qip_cvpr24/LICENSE": "78435a7801c04a4c0f600fc115dc2c9f43479c8d0cd192b8751ea21f0471d4d5",
    "results/qip_bench.json": "6ec751532daca63511503d21cfa24f4ad875038dfa54bc05db550a7bcc0ca817",
}


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def main():
    for name, digest in HASHES.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"Checksum failed for {name}")
    data = json.loads((ROOT / "results/qip_bench.json").read_text())
    rows = data["rows"]
    expected = set(itertools.product((6, 8), (1, 3, 7), ("mode", "avg")))
    observed = {(r["t"], r["shots"], r["mode"]) for r in rows}
    require(expected == observed and len(rows) == len(expected), "Incomplete configuration set")
    count = 0
    for r in rows:
        for variant in ("original", "fast"):
            times = r[variant + "_ms"]
            require(len(times) == data["timed_repeats"] == 5, "Unexpected repeat count")
            require(median(times) == r[variant + "_median_ms"], "Median mismatch")
        require(r["original_median_ms"] / r["fast_median_ms"] == r["speedup"], "Speedup mismatch")
        require(r["bitwise_mismatches"] == 0 and r["rng_next_draw_equal"], "Unexpected regression")
        checks = data["elements_per_timed_call"] * 5 + 3 * (2 ** r["t"] + 4)
        require(r["compared"] == checks, "Comparison count mismatch")
        count += checks
    require(count == data["compared"] == 988944, "Total comparison count mismatch")
    print(f"Verified archived inputs and medians for {len(rows)} configurations and {count:,} comparisons.")


if __name__ == "__main__":
    main()
