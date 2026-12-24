"""Adaptive two-stage Key index sampling with finite-precision QIP."""
from dataclasses import dataclass
import math
from importlib.util import find_spec
from types import SimpleNamespace

import torch

ARMS = ("CC", "CQ", "QC", "QQ", "CA", "CR", "CI", "C6")
D, B = 128, 128


@dataclass(frozen=True)
class KVLayout:
    """Capacity includes 32 initial positions, a tail, evidence and 128 winners."""

    capacity: int = 480
    recent: int = 320
    shift: float = 0.5

    def __post_init__(self):
        if type(self.capacity) is not int or type(self.recent) is not int:
            raise TypeError("capacity and recent must be integers")
        if self.recent < 128 or self.evidence_count < 0:
            raise ValueError("Need at least 128 recent positions and room for all winners")
        if not math.isfinite(self.shift) or self.shift < 0:
            raise ValueError("shift must be a finite nonnegative multiplier")

    @property
    def evidence_count(self):
        return self.capacity - 32 - self.recent - B


def _partition(n, device, layout, priority):
    """Leave free positions in chronological order before interleaving."""
    if n < layout.capacity - B + 10 * B:
        raise ValueError("Need at least ten free positions per bucket")
    positions = torch.arange(n, device=device)
    end = n - layout.recent
    anchors = torch.cat([positions[:32], positions[end:]])
    count = layout.evidence_count
    if count == 0:
        if priority is not None:
            raise ValueError("This layout has no evidence slots")
        return anchors, positions[32:end]
    if priority is None:
        raise ValueError("Supply one priority score per prefix position")
    scores = torch.as_tensor(priority, device=device)
    if scores.shape != (n,) or scores.is_complex() or not torch.isfinite(scores).all():
        raise ValueError("priority must have shape [prefix] with finite real scores")
    # A stable ordering assigns tied tokens to the earliest available positions.
    indices = torch.argsort(scores[32:end].double(), descending=True, stable=True)
    anchors = torch.cat([anchors, indices[:count] + 32])
    free = torch.ones(n, dtype=torch.bool, device=device)
    free[anchors] = False
    return anchors, positions[free]


@torch.no_grad()
def prepare(keys, queries, thresholds, *, layout=KVLayout(), priority=None):
    """Prepare per-group calibration. keys [G,N,128], queries [G,H,128] stacked
    across the intended probe positions/heads. thresholds are dimensionless multipliers.
    Supply only the prefix as keys, excluding any suffix and generation capacity.
    """
    if keys.ndim != 3 or keys.shape[2] != D or keys.shape[1] == 0:
        raise ValueError("Expected [groups, prefix positions, 128] keys")
    n = keys.shape[1]
    if queries.ndim != 3 or queries.shape[0] != len(keys) or queries.shape[2] != D:
        raise ValueError("Expected [groups, probes, 128] queries")
    if not len(keys) or not queries.shape[1] or keys.device != queries.device:
        raise ValueError("Empty groups/probes or different devices")
    if not keys.is_floating_point() or not queries.is_floating_point():
        raise TypeError("Keys and queries must have real floating-point dtypes")
    q = queries.double()
    dev = keys.device
    anchor, free = _partition(n, dev, layout, priority)
    tail = keys[:, -128:].double()
    center = tail.mean(1, keepdim=True)
    v = tail - center
    pilot = torch.bmm(q, v.transpose(1, 2)) / math.sqrt(D)
    avg = (q / pilot.square().mean(-1, keepdim=True).sqrt().clamp_min(.35)).mean(1)
    tail_scores = (v * avg[:, None]).sum(-1) / math.sqrt(D)
    # Compute the cut before sorting the calibration scores and Boltzmann
    # temperature after sorting them. Preserve both reduction orders.
    rms = tail_scores.square().mean(1, keepdim=True).sqrt().clamp_min(1e-7)
    soft_rms = tail_scores.sort(dim=-1).values.square().mean(1, keepdim=True).sqrt().clamp_min(1e-7)
    th = torch.as_tensor(thresholds, dtype=torch.double, device=dev).reshape(-1, 1)
    if th.numel() not in (1, len(keys)):
        raise ValueError("Expected one threshold or one per group")
    if not torch.isfinite(th).all():
        raise ValueError("Thresholds must be finite")
    j = torch.arange(B, device=dev)
    return SimpleNamespace(n=n, G=len(keys), j=j, free=free, anchor=anchor,
                           w=(len(free) + B - 1 - j) // B, w_min=len(free)//B,
                           w_max=(len(free)+B-1)//B, avg=avg, c=center,
                           length=avg.norm(dim=1, keepdim=True)/math.sqrt(D),
                           cut=th*rms, tail_rms=soft_rms)


def _random(p, shape, seed, dtype=torch.double):
    rng = torch.Generator(device=p.w.device).manual_seed(seed)
    return torch.rand(shape, device=p.w.device, generator=rng, dtype=dtype)


def _classical(p, count, seed):
    u = _random(p, (count, p.G, B), seed)
    order = (u * (p.w - torch.arange(count, device=p.w.device)[:, None, None])).long()
    for j in reversed(range(count-1)):
        order[j+1:] = torch.where(order[j+1:] == order[j], p.w-1-j, order[j+1:])
    return p.free[order * B + p.j]


def _slope(mu, soft):
    # K4 initial phase. For rechecks use YLC2 with delta = .5.
    if soft:
        phases = [(math.pi, math.pi)]
    else:
        t = math.cosh(math.acosh(2.) / 5.)
        s = math.sqrt(1. - 1./(t*t))
        r = [2*math.atan(1/(math.tan(2*math.pi*j/5)*s)) for j in (1, 2)]
        phases = zip(reversed(r), r)
    ar, ai = torch.ones_like(mu), torch.zeros_like(mu)
    br, bi = torch.zeros_like(mu), torch.zeros_like(mu)
    for a, b in phases:
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        br, bi = ((ca*br-sa*bi)-((1-ca)*ar+sa*ai), (sa*br+ca*bi)-(-sa*ar+(1-ca)*ai))
        ar, ai = ((cb*ar-sb*ai)-((1-cb)*br+sb*bi)*mu,
                  (sb*ar+cb*ai)-(-sb*br+(1-cb)*bi)*mu)
    return (br*br+bi*bi) + 2*(ar*br+ai*bi)


def _grid(device, bits=8):
    if type(bits) is not int or not 4 <= bits <= 10:
        raise ValueError("bits must be an integer from 4 to 10")
    half = 1 << (bits - 1)
    m = torch.arange(half, dtype=torch.double, device=device)
    g = -(m * (math.pi / half)).cos()
    g[0], g[half // 2] = -1., 0.
    return g


def _phase_table(grid):
    states = 2 * grid.numel()
    phase = torch.arange(states, device=grid.device, dtype=torch.double) * (math.pi / states)
    return phase, torch.cat((grid, grid.new_ones(1), grid[1:].flip(0)))


def _acceptance(z, scale, cut, temp, phase, bins):
    angle = .5 * torch.acos((-z / scale.clamp_min(1e-30)).clamp(-1, 1))
    w = (phase - angle[:, None]).sin_().square_().clamp_min_(1e-26).reciprocal_()
    a = scale[:, None] * bins - cut
    a = (a / temp).clamp(-80., 0.).exp() if temp is not None else (a > 0.).double()
    return ((w * a).sum(1) / w.sum(1)).clamp(0., 1.)


@torch.no_grad()
def address_probabilities(scores, scales, cutoff, *, temperature=None, bits=8):
    """Compute the nomination law of one bucket from its projected scores.

    The scale of each score is the query norm times the centered Key norm
    divided by sqrt(128). A positive temperature selects the first-stage
    Boltzmann rule. Omit it to obtain the hard recheck distribution.
    The streaming selector does not need this materialized distribution.
    """
    if scores.ndim != 1 or scores.numel() == 0 or scores.shape != scales.shape:
        raise ValueError("Expected nonempty 1D scores and matching scales")
    if scores.device != scales.device or scores.is_complex() or scales.is_complex():
        raise ValueError("Expected real scores and scales on the same device")
    z, scale = scores.double(), scales.double()
    if (not torch.isfinite(z).all() or not torch.isfinite(scale).all()
            or (scale < 0).any() or not math.isfinite(cutoff)):
        raise ValueError("Expected finite inputs and nonnegative scales")
    if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    phase, bins = _phase_table(_grid(z.device, bits))
    flag = torch.cat([_acceptance(x, r, cutoff, temperature, phase, bins)
                      for x, r in zip(z.split(4096), scale.split(4096))])
    mu = flag.mean()
    prob = (1 + _slope(mu, temperature is not None) * (flag - mu)).clamp_min(0.)
    return prob / prob.sum()


def _reference(keys, ids, group, width, u, center, query, norm, cut, temp, grid, soft):
    # Stream one candidate per bucket while summing over the phase register.
    phase, bins = _phase_table(grid)
    cutoff = cut[group]
    temperature = temp[group] if soft else None
    total = torch.zeros_like(width, dtype=torch.double)
    for i, idx in enumerate(ids):
        key = keys[group, idx]
        v = key.double() - center[group, 0]
        z = (v * query[group]).sum(-1) / math.sqrt(D)
        scale = norm[group, 0] * v.norm(dim=1)
        y = _acceptance(z, scale, cutoff, temperature, phase, bins)
        total = torch.where(i < width, total+y, total)
        if i == 0:
            pos = idx.expand(3, -1).clone()
            data = key.expand(3, -1, -1).clone()
        else:
            yes = (i < width) & (u[i]*total < y)
            no = (i < width) & (u[i]*(i+1.-total) < 1.-y)
            for j, mask in ((1, yes), (2, no)):
                pos[j] = torch.where(mask, idx, pos[j])
                data[j] = torch.where(mask[:, None], key, data[j])
    return pos, data, total / width


def _nominate(p, src, seed, group, bucket, soft, grid, backend):
    width = p.w[bucket]
    h = p.w_max if soft else int(width.max())
    # Keep the original RNG shapes even though the kernel flattens the groups.
    shape = (p.G, B) if soft else (len(group),)
    r = _random(p, (h, *shape), seed, torch.float32)
    valid = (torch.arange(h, device=src.device)[:, None] < width).view_as(r)
    rank = r.masked_fill(~valid, 2.).argsort(dim=0).masked_fill_(~valid, 0)
    ids = p.free[rank.view(h, -1)*B + bucket]
    u = _random(p, (h+1, *shape), seed+5).view(h+1, -1)
    cut = 2.*p.tail_rms if soft else p.cut
    if backend == 'triton':
        from ._triton import stream
    else:
        stream = _reference
    pos, data, mu = stream(src, ids, group, width, u, p.c, p.avg, p.length,
                           cut, .6*p.tail_rms, grid, soft)
    slope = _slope(mu, soft)
    rev = slope < 0.
    mix = torch.where(rev, -(1.-mu)*slope, mu*slope).clamp(0., 1.)
    idx = torch.where(u[-1] >= mix, 0, rev.long()+1)
    cols = torch.arange(len(group), device=src.device)
    # Winner key is already retained. No extra fetch from the original cache.
    return pos[idx, cols], data[idx, cols]


def _route(z, rule, seed, p):
    rank = torch.argsort(z, dim=1, stable=True).argsort(dim=1)
    need = rank < 96
    if rule == 'A':
        cm = rank < 48
    elif rule == 'I':
        cm = need & (rank >= 48)
    elif rule == 'R':
        u = _random(p, z.shape, seed+23091).masked_fill(~need, float('inf'))
        cm = u.argsort(1).argsort(1) < 48
    else:
        cm = need if rule in ('C', '6') else torch.zeros_like(need)
    return cm, need & ~cm


@torch.no_grad()
def select(p, read, src, arm, seed, *, backend='auto', bits=8, rechecks=None):
    """read(idx) must gather from src [G, prefix, 128]. Only CC allows an
    override for the number of fresh classical candidates at the second stage.
    Returns positions, retained keys, scores and access counts. Inference only.
    """
    if arm not in ARMS or backend not in ('triton', 'torch', 'auto'):
        raise ValueError("Unknown arm or backend")
    if (src.ndim != 3 or len(p.j) != B or src.shape[0] != p.G or src.shape[1] < p.n
            or src.shape[2] != D or p.w_min < 10 or src.device != p.w.device):
        raise ValueError("The cache and the prepared 128-bucket geometry must match")
    if type(bits) is not int or not 4 <= bits <= 10:
        raise ValueError("bits must be an integer from 4 to 10")
    if rechecks is not None and (arm != 'CC' or type(rechecks) is not int or not 5 <= rechecks <= 10):
        raise ValueError("Only CC accepts rechecks, an integer from 5 to 10")
    k2 = rechecks if rechecks is not None else (6 if arm == 'C6' else 5)
    if p.w_min < 3 + k2:
        raise ValueError("The smallest bucket cannot supply that many distinct probes")
    fast = (bits == 8 and src.is_cuda and src.dtype == torch.bfloat16
            and src.stride()[1:] == (D, 1))
    if backend == 'auto':
        backend = 'triton' if fast and find_spec('triton') is not None and torch.version.cuda else 'torch'
    if backend == 'triton' and not fast:
        raise ValueError("Triton requires 8 bits and CUDA BF16 keys with contiguous rows")
    grid = _grid(src.device, bits) if 'Q' in arm or arm in ('CA', 'CI', 'CR') else None
    first_q = arm[0] == 'Q'
    extra = None
    if first_q:
        groups = torch.arange(p.G, device=src.device).repeat_interleave(B)
        buckets = p.j.repeat(p.G)
        pos, key = _nominate(p, src, seed, groups, buckets, True, grid, backend)
        pos, key = pos.view(p.G, B), key.view(p.G, B, D)
        z = ((key.double()-p.c)*p.avg[:, None]).sum(-1)/math.sqrt(D)
        if arm == 'QC':
            ids = _classical(p, 6, seed+71231)
            extra = torch.where(ids[:5] == pos[None], ids[5:6], ids[:5])
    else:
        ids = _classical(p, 3+k2, seed)
        extra = ids[3:]
        for i in range(3):
            k = read(ids[i])
            t = ((k.double()-p.c)*p.avg[:, None]).sum(-1)/math.sqrt(D)
            if i == 0:
                pos, key, z = ids[i].clone(), k, t
            else:
                pos = torch.where(t>z, ids[i], pos)
                key = torch.where((t>z)[:, :, None], k, key)
                z = torch.maximum(z, t)
    cm, qm = _route(z, arm[1], seed, p)
    nc = {'C': 96, '6': 96, 'Q': 0}.get(arm[1], 48)*p.G
    nq = 96*p.G-nc
    source = (len(p.free) if first_q else 3*B)*p.G + k2*nc
    if nq:
        g, b = torch.where(qm)
        new, landed = _nominate(p, src, seed+8807, g, b, False, grid, backend)
        score = ((landed.double()-p.c[g, 0])*p.avg[g]).sum(-1)/math.sqrt(D)
        use = score > z[g, b]
        pos[g, b] = torch.where(use, new, pos[g, b])
        key[g, b] = torch.where(use[:, None], landed, key[g, b])
        z[g, b] = torch.maximum(z[g, b], score)
        source += int(p.w[b].sum())
    if nc:
        g, b = torch.where(cm)
        for i in range(k2):
            j = extra[i, g, b]
            k = src[g, j]
            t = ((k.double()-p.c[g, 0])*p.avg[g]).sum(-1)/math.sqrt(D)
            use = t > z[g, b]
            pos[g, b] = torch.where(use, j, pos[g, b])
            key[g, b] = torch.where(use[:, None], k, key[g, b])
            z[g, b] = torch.maximum(z[g, b], t)
    return pos, key, z, dict(ideal=(3*B+96*k2)*p.G, source=source, quantum_retries=nq,
                             classical_retries=nc, extra_if_fetch=(B*p.G if first_q else 0)+nq,
                             cap=3+k2)


@torch.no_grad()
def choose(keys, queries, thresholds, arm="CQ", seed=1, *, backend="auto",
           layout=KVLayout(), priority=None, bits=8, rechecks=None):
    """Return original prefix indices in order, shaped [groups, layout.capacity]."""
    p = prepare(keys, queries, thresholds, layout=layout, priority=priority)

    def read(idx):
        return keys.gather(1, idx[:, :, None].expand(-1, -1, D))

    pos, _, _, _ = select(p, read, keys, arm, seed, backend=backend,
                           bits=bits, rechecks=rechecks)
    return torch.cat([p.anchor.expand(p.G, -1), pos], dim=1).sort(dim=1).values
