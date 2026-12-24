# QIP-SparseAttention

Direct Key index sampling for sparse attention with finite-precision quantum inner products (QIP).

This package selects a subset of a long prefix after prefill. It keeps the beginning, recent tokens and optional text evidence, then samples one additional position from each of 128 interleaved buckets. Each layer and KV head selects its own positions. PyTorch and an optional Triton kernel simulate quantum measurements on classical hardware.

## Quick start

Use Python 3.10 or later with PyTorch 2.5 or later. Run this command from the repository root.

```sh
python -m pip install .
```

This example uses two synthetic KV groups and a synthetic priority vector. The scalar threshold is illustrative.

```python
import torch
from qip_sparse_attention import QWEN_LAYOUT, attend, compact

torch.set_num_threads(1)
rng = torch.Generator().manual_seed(11)
k, v = torch.randn(2, 2, 4096, 128, generator=rng)
probes = torch.randn(2, 28, 128, generator=rng)
priority = torch.rand(4096, generator=rng)

positions, kc, vc, bias, counts = compact(
    k, v, probes, 1.5, arm="CQ", seed=49,
    layout=QWEN_LAYOUT, priority=priority, bits=8,
)
assert positions.shape == bias.shape == (2, 1120)
assert kc.shape == vc.shape == (2, 1120, 128)
assert counts["ideal"] == 2 * 864

# One step over the retained prefix and the current token.
query = torch.randn(2, 7, 128, generator=rng)
key, value = torch.randn(2, 2, 1, 128, generator=rng)
out = attend(query, torch.cat([kc, key], 1), torch.cat([vc, value], 1), bias)
assert out.shape == query.shape
```

## Prefix layout

| Layout | Initial | Recent | Evidence | Bucket winners | Total | Log-width multiplier |
|---|---:|---:|---:|---:|---:|---:|
| `KVLayout()` (default) | 32 | 320 | 0 | 128 | 480 | 0.5 |
| `QWEN_SMALL` | 32 | 128 | 192 | 128 | 480 | 0 |
| `QWEN_LAYOUT` | 32 | 128 | 832 | 128 | 1,120 | 0.5 |

For a custom layout, use `KVLayout(capacity=1120, recent=128, shift=0.5)`. Keep at least 128 recent tokens for calibration. The prefix must have at least `capacity - 128 + 128 * max(10, 3 + k)` tokens, where the default recheck budget `k` is 5. Use full attention for shorter prefixes.

For layouts with evidence slots, provide a finite score for each prefix token in a shared one-dimensional `priority` vector. Higher scores win and ties favor earlier positions. The remaining positions stay in chronological order before interleaving. For the default layout, omit `priority`.

## Qwen2.5-7B base integration

Use one sequence at a time. Provide post-RoPE prefix Keys and their Values in layer-major, KV-head-major order. Keep the question suffix separate. The model has 28 layers, 4 KV heads per layer and 7 query heads per KV head.

* `group_queries(q)` takes question queries shaped `[28, 4, 7, time, 128]`. Supply at least four prefilled question positions, ending just before the first decoding input. It collects four positions from the latest 13 or fewer tokens and returns `[112, 28, 128]`.
* `QWEN_THRESHOLDS` holds 112 frozen, signed cutoffs in units of the tail RMS. Other models need their own calibration. The reference implementation uses double precision internally and supports CPU or CUDA.
* `evidence_scores(text, question, offsets)` ranks tokens with a frozen linear sentence scorer. The document format uses consecutive blocks such as `Passage 1:\nTitle\nBody` on separate lines. Exclude the question suffix from the document. Supply one half-open character span per prefix token relative to the document. Use tokenizer offsets from the original prompt to preserve token boundaries.

Use the same group order for all tensors in the following adapter.

```python
from qip_sparse_attention import (
    QWEN_LAYOUT, QWEN_THRESHOLDS, compact, evidence_scores, group_queries,
)

def compress_prefix(keys, values, question_queries, text, question, offsets, seed):
    # keys and values have shape [28, 4, prefix_length, 128].
    return compact(
        keys.flatten(0, 1), values.flatten(0, 1),
        group_queries(question_queries), QWEN_THRESHOLDS,
        arm="CQ", seed=seed, layout=QWEN_LAYOUT,
        priority=evidence_scores(text, question, offsets),
    )
```

The returned positions are the original sorted indices. Keep logical RoPE positions unchanged. Append the uncompressed question suffix and all visible generated tokens to each group's compact cache. The additive bias is zero for fixed positions and `shift * log(bucket_width)` for each winner. The `attend` helper zero-extends it for appended tokens and computes one grouped attention step. Pass only visible rows, excluding unused cache capacity. Use `choose` to obtain indices alone.

## Selection and accounting

| Policy | First nomination | Recheck of the weakest 96 buckets |
|---|---|---|
| `CC` | Best of 3 distinct classical probes | Best of 5 fresh probes by default. Set `rechecks=5` through `10` |
| `C6` | Same as CC | Six fresh probes |
| `CQ` | Same as CC | One hard-threshold QIP address draw |
| `QQ` | One Boltzmann QIP address draw | One hard-threshold QIP address draw |
| `QC` | One Boltzmann QIP address draw | Five fresh classical probes |
| `CA`, `CR`, `CI` | Same as CC | Split the 96 rechecks evenly. Assign classical probes to the weakest 48, a random 48, or the stronger 48, respectively |

The higher-scoring candidate survives. Quantum nominations can repeat an address. Set `bits=4` through `10` to change the phase readout resolution. The default `backend="auto"` uses Triton for 8-bit sampling on CUDA BF16 Keys with contiguous rows when available. Other cases use PyTorch. Explicit `backend="triton"` requires the supported configuration.

`address_probabilities(scores, scales, cutoff, bits=8)` computes the hard recheck distribution for one bucket. For the first stage use `cutoff=2*rms` and `temperature=0.6*rms`. This helper accepts precomputed projections. The online sampler streams candidate Keys without constructing a full score table.

Counters sum over groups. The default budget is 384 initial units plus 480 recheck units per group. `ideal` counts these abstract calls and `cap` is the maximum per bucket. `extra_if_fetch` gives the additional charge if each quantum nomination incurs one address retrieval. `source` counts valid candidate Key rows read in the simulation. The simulator scans the active quantum buckets. These counters exclude text scoring, calibration, packing and hardware-specific loading or gate costs.

## Optional scalar readout

[The C++ source](qip_sparse_attention/cpu_readout.cpp) implements a separate optimized CPU readout for normalized inner products. It derives from [Hao Xiong's QIP simulator](https://github.com/ShawXh/qip_cvpr24/tree/6cddc89e0cc343dd4f650fc5bf965025539cd985) and retains the upstream MIT notice. See [Xiong et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Xiong_Circuit_Design_and_Efficient_Simulation_of_Quantum_Inner_Product_and_CVPR_2024_paper.pdf) for the underlying circuit and simulation.

To build it on demand, install Ninja and a C++17 compiler. Use a Python environment with a space-free installation path. The operation updates a detached, contiguous CPU float32 tensor in place. The number of shots is `2 * sample_times + 1`. Aggregation accepts `"mode"` or `"avg"`.

```python
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
import qip_sparse_attention as qip

source = Path(qip.__file__).with_name("cpu_readout.cpp")
readout = load(name="qip_readout", sources=[str(source)], extra_cflags=["-O3"])
readout.set_seed(1)
x = torch.tensor([-0.7, 0.1, 0.9], dtype=torch.float32)
readout.qip(x, bits=8, sample_times=1, mode="mode")
```
