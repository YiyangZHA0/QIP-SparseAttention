"""Streaming, finite-precision QIP readout for 128-dimensional BF16 keys."""
import triton
import triton.language as tl
import torch


@triton.jit
def _accept(x, scale, cut, temp, grid, d, SOFT: tl.constexpr):
    # Combine m and 256-m. The shared factor 4 cancels when normalizing.
    diff = x - grid
    w = (1.0 - x * grid) / tl.maximum(diff * diff, 1.e-32)
    w = tl.where(d == 0, 0.5 / tl.maximum(1.0 + x, 1.e-30), w)
    plus = 0.5 / tl.maximum(1.0 - x, 1.e-30)
    if SOFT:
        a = tl.exp(tl.minimum(0., tl.maximum(-80., (grid * scale - cut) / temp)))
        b = tl.exp(tl.minimum(0., tl.maximum(-80., (scale - cut) / temp)))
        yes = tl.sum(w * a, 0) + plus * b
    else:
        yes = tl.sum(tl.where(grid * scale > cut, w, 0.), 0)
        yes += tl.where(scale > cut, plus, 0.)
    return tl.minimum(1., tl.maximum(0., yes / (tl.sum(w, 0) + plus)))


@triton.jit
def _stream(K, Id, Group, Width, U, C, Q, Norm, Cut, Temp, Grid,
            Pos, Data, Mean, RowStride, Count, MaxWidth, SOFT: tl.constexpr):
    # One program per live bucket. No materialized tensor of all key scores.
    b = tl.program_id(0)
    d = tl.arange(0, 128)
    g = tl.load(Group + b)
    width = tl.load(Width + b)
    center = tl.load(C + g * 128 + d)
    query = tl.load(Q + g * 128 + d)
    norm = tl.load(Norm + g)
    cut = tl.load(Cut + g)
    temp = tl.load(Temp + g)
    grid = tl.load(Grid + d)
    total = tl.full((), 0., tl.float64)
    hit = tl.full((), 0, tl.int64)
    miss = tl.full((), 0, tl.int64)
    hkey = tl.full((128,), 0., tl.float32)
    mkey = tl.full((128,), 0., tl.float32)
    # Padded entries occur only after the last valid entry. Do not read them.
    for i in range(0, width):
        idx = tl.load(Id + i * Count + b)
        k = tl.load(K + g * RowStride + idx * 128 + d).to(tl.float32)
        v = k.to(tl.float64) - center
        z = tl.sum(v * query, 0) / tl.sqrt(tl.full((), 128., tl.float64))
        scale = norm * tl.sqrt(tl.sum(v * v, 0))
        x = tl.maximum(-1., tl.minimum(1., z / tl.maximum(scale, 1.e-30)))
        prob = _accept(x, scale, cut, temp, grid, d, SOFT)
        total += prob
        u = tl.load(U + i * Count + b)
        yes = (i == 0) | (u * total < prob)
        no = (i == 0) | (u * ((i + 1).to(tl.float64) - total) < 1. - prob)
        hit = tl.where(yes, idx, hit)
        miss = tl.where(no, idx, miss)
        hkey = tl.where(yes, k, hkey)
        mkey = tl.where(no, k, mkey)
        if i == 0:
            tl.store(Pos + b, idx)
            tl.store(Data + b * 128 + d, k)
    tl.store(Pos + Count + b, hit)
    tl.store(Pos + 2 * Count + b, miss)
    tl.store(Data + (Count + b) * 128 + d, hkey)
    tl.store(Data + (2 * Count + b) * 128 + d, mkey)
    tl.store(Mean + b, total / width)


def stream(keys, ids, group, width, u, center, query, norm, cut, temp, grid, soft):
    n = group.numel()
    mean = query.new_empty(n)
    pos = ids.new_empty((3, n))
    data = keys.new_empty((3, n, 128))
    with torch.cuda.device(keys.device):
        _stream[(n,)](keys, ids.contiguous(), group.contiguous(), width.contiguous(),
                      u, center.contiguous(), query.contiguous(), norm.contiguous(),
                      cut.contiguous(), temp.contiguous(), grid, pos, data, mean,
                      keys.stride(0), n, ids.shape[0], soft, num_warps=1, enable_fp_fusion=False)
    return pos, data, mean


@triton.jit
def _check(X, Scale, Cut, T, Grid, Out, SOFT: tl.constexpr):
    b = tl.program_id(0)
    d = tl.arange(0, 128)
    value = _accept(tl.load(X + b), tl.load(Scale + b), tl.load(Cut + b),
                    tl.load(T + b), tl.load(Grid + d), d, SOFT)
    tl.store(Out + b, value)


def check_prob(x, scale, cut, temp, grid, soft):
    out = torch.empty_like(x)
    _check[(x.numel(),)](x, scale, cut, temp, grid, out, soft,
                         num_warps=1, enable_fp_fusion=False)
    return out
