# QIP-SparseAttention

**Direct Key sampling for sparse attention with finite-precision quantum inner products.**

This research code simulates quantum address measurements on classical hardware. It combines the CPU readout from [Xiong et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Xiong_Circuit_Design_and_Efficient_Simulation_of_Quantum_Inner_Product_and_CVPR_2024_paper.pdf) with a separate two-stage selector for long-context KV caches. The selector can use classical probes, quantum sampling, or a mixture of the two. It operates on a prefix after prefill.

## Quick start

Run these commands in a Python environment containing PyTorch. The CPU path uses PyTorch alone. The fused path uses Triton on NVIDIA CUDA with contiguous BF16 rows. The recorded GPU tests used PyTorch 2.14.0a0 (nv26.08) and Triton 3.8.0.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m benchmarks.smoke
```

Use a single prefix per call. A group corresponds to one layer and KV head. Supply post-rotation queries stacked across heads and probe positions. This example uses synthetic tensors and an illustrative calibration multiplier.

```python
import torch
from qip_sparse_attention import compact

torch.set_num_threads(1)
rng = torch.Generator().manual_seed(11)
k, v = torch.randn(2, 2, 4096, 128, generator=rng).bfloat16()
probes = torch.randn(2, 8, 128, generator=rng)
positions, kc, vc, bias, counters = compact(k, v, probes, 1.5, arm="CQ", seed=49)
assert positions.shape == bias.shape == (2, 480)
assert kc.shape == vc.shape == (2, 480, 128)
print(counters)
```

The compact cache retains 32 initial tokens and 320 recent tokens. Each of the 128 interleaved buckets contributes one additional Key and its matching Value. Append the uncompressed prompt suffix and new tokens separately. Preserve logical positions for future rotary embeddings. The output bias is an additive correction of half the log bucket width on the selected rows, with zero at fixed positions. Add zero bias for new tokens. The selector expects 128-dimensional Keys and at least 1,632 prefix positions.

## Selection policy

* **CC** draws three distinct classical candidates in each bucket and keeps the best. The weakest 96 winners per group receive five more distinct probes.
* **CQ** starts with the same classical winner and uses an 8-bit quantum address sampler for the recheck. Retain the higher-scoring candidate.
* **QQ** uses quantum sampling at both stages. The first stage uses a Boltzmann acceptance function and one amplification step. The second uses a hard threshold with a two-step fixed-point schedule.
* **QC** draws a quantum candidate and rechecks it with five distinct classical candidates.
* **CA**, **CR** and **CI** split 96 rechecks evenly across the two methods. CA assigns the 48 weakest buckets to classical probes. CR assigns randomly and CI reverses CA.
* **C6** is a classical control with six fresh probes during rechecking.

All policies except C6 use 864 ideal query units per group. C6 uses 960. The simulator scans each active quantum bucket to generate a draw. The source counter tracks valid candidate rows in that model. Its units differ from hardware memory transactions and bytes. Calibration and packing are excluded from these counters.

## Implementation and evidence

| Location | Contents |
|---|---|
| [CPU simulator](cpu_qip/README.md) | Pinned upstream C++ source and MIT notice, optimized build, and seeded CPU tests |
| [Selector](qip_sparse_attention/selector.py) | Two-stage routing and a 256-bin PyTorch reference implementation |
| [Fused kernel](qip_sparse_attention/_triton.py) | Paired phases, streamed reservoir sampling and compact second-stage reads |
| [Cache](qip_sparse_attention/cache.py) | Compact KV tensors and aligned logit bias |
| [Benchmark notes](benchmarks/README.md) | Protocol, recorded measurements and limitations |

The CPU sampler accepts precomputed scores. The GPU simulator samples indices and uses a different code path. Their speedups measure different operations. Neither timing measures quantum hardware. The archive replay uses held-out evaluation inputs for engineering checks only. It does not train a model, compute new QA scores or establish a deployment speedup.

This is a source snapshot of the core implementation. Model weights, benchmark passages, private research history and the original R52 execution environment are excluded. The original C++ source retains its [upstream MIT license](cpu_qip/reference/qip_cvpr24/LICENSE).
