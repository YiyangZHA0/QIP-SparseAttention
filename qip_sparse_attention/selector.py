"""Two-stage 8-bit selector. Same public random draws, bucket geometry and quotas as R52."""
import math
from importlib.util import find_spec
from types import SimpleNamespace

import torch

ARMS = ("CC", "CQ", "QC", "QQ", "CA", "CR", "CI", "C6")
D, B = 128, 128


@torch.no_grad()
def prepare(keys, queries, thresholds):
    """Prepare per-group calibration. keys [G,N,128], queries [G,H,128] stacked
    across the intended probe positions/heads. thresholds are dimensionless multipliers.
    Supply only the prefix as keys, excluding any suffix and generation capacity.
    """
    if keys.ndim != 3 or keys.shape[2] != D or keys.shape[1] < 352 + 10 * B:
        raise ValueError("Expected [groups, >=1632 prefix positions, 128] keys")
    n = keys.shape[1]
    if queries.ndim != 3 or queries.shape[0] != len(keys) or queries.shape[2] != D:
        raise ValueError("Expected [groups, probes, 128] queries")
    if not len(keys) or not queries.shape[1] or keys.device != queries.device:
        raise ValueError("Empty groups/probes or different devices")
    if not keys.is_floating_point() or not queries.is_floating_point():
        raise TypeError("Keys and queries must have real floating-point dtypes")
    q = queries.double()
    dev = keys.device
    tail = keys[:, -128:].double()
    center = tail.mean(1, keepdim=True)
    v = tail - center
    pilot = torch.bmm(q, v.transpose(1, 2)) / math.sqrt(D)
    avg = (q / pilot.square().mean(-1, keepdim=True).sqrt().clamp_min(.35)).mean(1)
    tail_scores = (v * avg[:, None]).sum(-1) / math.sqrt(D)
    # R52 computes cut before sorting the calibration scores and Boltzmann
    # temperature after sorting them. Preserve both reduction orders.
    rms = tail_scores.square().mean(1, keepdim=True).sqrt().clamp_min(1e-7)
    soft_rms = tail_scores.sort(dim=-1).values.square().mean(1, keepdim=True).sqrt().clamp_min(1e-7)
    th = torch.as_tensor(thresholds, dtype=torch.double, device=dev).reshape(-1, 1)
    if th.numel() not in (1, len(keys)):
        raise ValueError("Expected one threshold or one per group")
    if not torch.isfinite(th).all():
        raise ValueError("Thresholds must be finite")
    j = torch.arange(B, device=dev)
    free = torch.arange(32, n - 320, device=dev)
    anchor = torch.cat([torch.arange(32, device=dev), torch.arange(n-320, n, device=dev)])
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


def _grid(device):
    m = torch.arange(128, dtype=torch.double, device=device)
    g = -(m * (math.pi / 128.)).cos()
    g[0], g[64] = -1., 0.
    return g


def _reference(keys, ids, group, width, u, center, query, norm, cut, temp, grid, soft):
    # Literal 256-bin PyTorch reference. Only one candidate per bucket is live.
    m = torch.arange(256, device=keys.device, dtype=torch.double)
    phase = m * (math.pi/256.)
    bins = torch.cat((grid, grid.new_ones(1), grid[1:].flip(0)))
    total = torch.zeros_like(width, dtype=torch.double)
    for i, idx in enumerate(ids):
        key = keys[group, idx]
        v = key.double() - center[group, 0]
        z = (v * query[group]).sum(-1) / math.sqrt(D)
        scale = norm[group, 0] * v.norm(dim=1)
        angle = .5*torch.acos((-z/scale.clamp_min(1e-30)).clamp(-1, 1))
        w = (phase - angle[:, None]).sin_().square_().clamp_min_(1e-26).reciprocal_()
        a = scale[:, None] * bins - cut[group]
        a = (a/temp[group]).clamp(-80., 0.).exp() if soft else (a > 0.).double()
        y = ((w*a).sum(1)/w.sum(1)).clamp(0., 1.)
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
def select(p, read, src, arm, seed, *, backend='auto'):
    """R52-compatible entry point. read(idx) must gather from src [G,capacity,128].
    Returns positions, retained keys, scores and access counts. Inference only.
    """
    if arm not in ARMS or backend not in ('triton', 'torch', 'auto'):
        raise ValueError("Unknown arm or backend")
    if (src.ndim != 3 or len(p.j) != B or src.shape[0] != p.G or src.shape[1] < p.n
            or src.shape[2] != D or p.w_min < 10 or src.device != p.w.device):
        raise ValueError("The cache and the prepared 128-bucket geometry must match")
    fast = src.is_cuda and src.dtype == torch.bfloat16 and src.stride()[1:] == (D, 1)
    if backend == 'auto':
        backend = 'triton' if fast and find_spec('triton') is not None and torch.version.cuda else 'torch'
    if backend == 'triton' and not fast:
        raise ValueError("Triton requires CUDA BF16 keys with contiguous rows")
    grid = _grid(src.device) if 'Q' in arm or arm in ('CA', 'CI', 'CR') else None
    k2 = 6 if arm == 'C6' else 5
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


def choose(keys, queries, thresholds, arm='CQ', seed=1, *, backend='auto'):
    """Return sorted history positions [G,480], including 32 sinks and 320 recent keys."""
    p = prepare(keys, queries, thresholds)
    def read(idx):
        return keys.gather(1, idx[:, :, None].expand(-1, -1, D))
    pos, _, _, _ = select(p, read, keys, arm, seed, backend=backend)
    return torch.cat([p.anchor.expand(p.G, -1), pos], dim=1).sort(dim=1).values
