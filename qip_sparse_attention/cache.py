"""Physical KV compaction and single-step grouped attention."""
import torch
from torch.nn.functional import pad, scaled_dot_product_attention

from .selector import D, KVLayout, prepare, select


@torch.no_grad()
def compact(keys, values, queries, thresholds, arm="CQ", seed=1, *, backend="auto",
            layout=KVLayout(), priority=None, bits=8, rechecks=None):
    """Return original positions, compact K and V, additive bias and counters.

    Both history tensors have shape [groups, prefix, 128]. Queries are
    post-rotation probes of shape [groups, probes, 128]. The optional priority
    vector is shared across groups. Counters exclude packing and calibration.
    """
    if (keys.shape != values.shape or values.device != keys.device
            or values.dtype != keys.dtype):
        raise ValueError("Key and Value caches must match in shape, device and dtype")
    p = prepare(keys, queries, thresholds, layout=layout, priority=priority)

    def gather(rows, indices):
        return rows.gather(1, indices[..., None].expand(-1, -1, D))

    pos, winners, _, meta = select(p, lambda i: gather(keys, i), keys, arm, seed,
                                   backend=backend, bits=bits, rechecks=rechecks)
    anchor = p.anchor.expand(p.G, -1)
    order, perm = torch.cat([anchor, pos], 1).sort(1)
    # Reuse the retained winners. The variable-width bias follows their indices.
    k = gather(torch.cat([gather(keys, anchor), winners], 1), perm)
    v = gather(values, order)
    shift = (layout.shift * p.w.double().log()).to(keys.dtype)
    logits = torch.cat([shift.new_zeros(len(p.anchor)), shift])
    return order, k, v, logits[perm], meta


@torch.no_grad()
def attend(query, keys, values, bias=None):
    """Evaluate one decoding step over the visible KV history.

    query is [groups, heads_per_group, 128]. keys and values have shape
    [groups, visible_positions, 128]. Include the current token in the visible
    history. The optional [groups, prefix] bias is zero-extended for new tokens.
    No padding, future positions or unused storage should be passed.
    """
    if (query.ndim != 3 or keys.ndim != 3 or keys.shape != values.shape
            or query.size(0) != keys.size(0) or query.size(2) != D or keys.size(2) != D
            or keys.size(1) == 0):
        raise ValueError("Expected grouped queries and matching nonempty K and V")
    mask = None
    if bias is not None:
        if bias.ndim != 2 or bias.size(0) != keys.size(0) or bias.size(1) > keys.size(1):
            raise ValueError("Expected a bias for the retained prefix of each group")
        extra = keys.size(1) - bias.size(1)
        mask = (pad(bias, (0, extra)) if extra else bias).unsqueeze(1)
    return scaled_dot_product_attention(query, keys, values, attn_mask=mask)
