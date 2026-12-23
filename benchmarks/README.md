# Engineering replay

Run `python benchmarks/report.py` at repository root to recalculate the medians from the supplied JSON files. The report script requires only the standard library. Run `python -m benchmarks.smoke` for a standalone synthetic example. Its calibration and input sizes differ from the paired measurements below.

## CPU readout

One thread on macOS arm64 processed 16,384 precomputed normalized inner products per trial. The median of five 8-bit trials with three shots and mode aggregation was 78.44 ms for the pinned upstream implementation and 3.03 ms for the optimized implementation. All 988,944 values in 12 configurations, including boundary checks, agreed bit for bit. The next RNG output also agreed. See [recheck](records/cpu_recheck.json) and [earlier run](../cpu_qip/results/qip_bench.json).

## GPU selection and packing

The same RTX 4090 ran the archived R52 selector and the new selector on identical model states. Each model processed the first three existing HotpotQA inputs. The number of prefix positions ranged from 10,918 to 11,084 on Mistral-7B-v0.3 and 9,814 to 9,868 on Qwen2.5-7B. The eight policies had three seeds and two timed cycles per input, with warm-up and balanced ordering. The table reports independent medians of 18 timed calls per cell. The speedup is the ratio of the medians. The 18 calls cover only three inputs.

| Policy | Mistral old → new (ms) | Ratio | Qwen old → new (ms) | Ratio |
|---|---:|---:|---:|---:|
| CC | 2.78 → 2.37 | 1.17× | 1.83 → 1.57 | 1.17× |
| CQ | 93.55 → 20.93 | 4.47× | 37.77 → 8.95 | 4.22× |
| QC | 166.00 → 45.94 | 3.61× | 58.21 → 18.79 | 3.10× |
| QQ | 256.69 → 64.43 | 3.98× | 94.14 → 26.02 | 3.62× |
| CA | 48.02 → 12.11 | 3.97× | 33.37 → 6.11 | 5.47× |
| CR | 48.08 → 12.12 | 3.97× | 33.50 → 6.19 | 5.42× |
| CI | 47.98 → 12.08 | 3.97× | 33.36 → 6.11 | 5.46× |
| C6 | 3.03 → 2.64 | 1.15× | 1.98 → 1.72 | 1.15× |

* The timed block includes the selector, the shared half-log-width adjustment and original cache packer. The optimized selector combines the 256 phase outcomes into 129 distinct bins, fuses per-bucket processing in Triton, skips unused draws, and moves several diagnostic checks out of the timed path. This measures the combined implementation changes. It excludes model loading, prefill, calibration, compilation and decoding.
* Each pair was checked for identical selected positions, retained Keys, scores, sorted positions and access counters. The first timed cycle also checked packed K, V, suffix and bias. All 144 distinct model/input/policy/seed combinations passed. All 288 timed pairs matched the archived R52 position hashes. These checks cannot guarantee the same sample for every floating-point boundary or device.
* A second numerical check used 2,640,704 valid positions from 32 R49 probe files and 1,290 boundary cases. Maximum absolute probability error was below 1e-14 for both gates. The number of valid candidate reads for the quantum simulator still exceeds that of CC.
* [Mistral timings](records/m7.json), [Qwen timings](records/q7.json), [numerical checks](records/probabilities.json).

## Scope and replication

The replay used the shared R52 calibration and packer with the `select` entry point. The standalone `prepare` and `compact` helpers have separate tests. The archived timing uses the same Triton kernel as this source snapshot. The snapshot also checks for availability of Triton before automatic dispatch and aligns the standalone calibration reduction order with R52.

`replay.py` and `stage.py` document the internal harness. They require the existing R49 probes, R52 input and result archives, model weights and prior Python modules. Those materials are excluded from the source package. Within that environment, set Q to the project root, J to its R52 directory, OUTPUT to an empty directory, and PYTHONPATH to include this package, the original worktree and R52/src. Run `python benchmarks/replay.py probs` from the original worktree using the absolute script path, then invoke `python benchmarks/stage.py` from this package to stage each model temporarily and run the paired comparison. The archive must remain read-only.
