"""Pack a single prefix with preselected anchors and one winner per bucket."""
import torch

from .selector import D, prepare, select


@torch.no_grad()
def compact(keys, values, queries, thresholds, arm="CQ", seed=1, *, backend="auto"):
    """Return (positions, K, V, additive logit bias, selection counters).

    The two history tensors must both have shape [groups, prefix, 128].
    Queries [groups, probes, 128] are supplied after any rotary embedding.
    Append the uncompressed suffix separately. Use logical positions to track
    the original sequence length. Counters exclude packing and calibration.
    """
    if (keys.shape != values.shape or values.device != keys.device
            or values.dtype != keys.dtype):
        raise ValueError("Key and Value caches must match in shape, device and dtype")
    p = prepare(keys, queries, thresholds)

    def gather(rows, indexes):
        return rows.gather(1, indexes[..., None].expand(-1, -1, D))

    pos, winners, _, meta = select(p, lambda i: gather(keys, i), keys, arm, seed,
                                   backend=backend)
    anchor = p.anchor.expand(p.G, -1)
    order, perm = torch.cat([anchor, pos], 1).sort(1)
    # Winners are already in memory. Only fetch the remaining fixed anchors.
    k = gather(torch.cat([gather(keys, anchor), winners], 1), perm)
    v = gather(values, order)
    shift = (.5 * p.w.double().log()).to(keys.dtype)
    logits = torch.cat([shift.new_zeros(len(p.anchor)), shift])
    return order, k, v, logits[perm], meta
