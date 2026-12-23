"""Verify the structure of paired observations and recalculate timing medians."""
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

DIR = Path(__file__).resolve().parent / "records"
ARMS = ('CC', 'CQ', 'QC', 'QQ', 'CA', 'CR', 'CI', 'C6')


def read(name):
    return json.loads((DIR / (name + ".json")).read_text())


def require(flag, detail):
    if not flag:
        raise ValueError(detail)


def table():
    cpu = read("cpu_recheck")
    require(cpu["bitwise_mismatches"]==0 and cpu["rng_next_draw_equal"], "CPU readout")
    require(len(cpu["rows"])==12 and cpu["compared"]==988944, "CPU coverage")
    row, = [r for r in cpu["rows"] if (r["t"],r["shots"],r["mode"])==(8,3,"mode")]
    a,b = median(row["original_ms"]), median(row["fast_ms"])
    print(f"CPU, 8 bits, 3 shots, mode: {a:.4f} -> {b:.4f} ms, {a/b:.2f}x")
    probs = read("probabilities")
    require(probs['real_rows'] == 2640704 and probs['edge_rows']==1290, "Probability coverage")
    print("Probability checks:",probs)
    for k in ("max_error_hard","max_error_boltzmann"):
        require(0<=probs[k]<1.e-10,k)
    expected = set(product(range(1,4),ARMS,range(3),range(2)))
    for model,g in [('q7',112),('m7',256)]:
        data = read(model)
        require(len(data)==len(expected) and
                {(r['item'],r['arm'],r['seed_label'],r['cycle']) for r in data}==expected, model)
        for r in data:
            require(r['groups']==g and r['checked_positions']==g*128, "Group count")
            require(r['ideal']==g*(960 if r['arm']=='C6' else 864), "Budget")
            require(r['quantum_retries']+r['classical_retries']==96*g, "Routing")
            for k in ['original_ms','optimized_ms']:
                require(math.isfinite(r[k]) and r[k]>0, k)
        matches = sum(1 for d in data if d['original_R52_mask'])
        require(matches == len(data), "Recorded R52 position mismatch")
        print(f"{model} old-mask matches {matches}/{len(data)} timing pairs")
        for name in ARMS:
            take = [r for r in data if r["arm"]==name]
            require(sum(r["original_first"] for r in take)==9, "Pair order")
            a,b = [median(r[k] for r in take) for k in ['original_ms','optimized_ms']]
            print(f"{model} {name} {a:7.2f} -> {b:6.2f} ms  {a/b:5.2f}x")


if __name__ == "__main__":
    table()
