"""Engineering replay against an existing, read-only R52 project. No labels or model updates."""
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time

import numpy as np
import torch
import triton

from qip_sparse_attention import select
from qip_sparse_attention._triton import check_prob
from qip_sparse_attention.selector import _grid, ARMS
from round34.direct import qip
from round44.select import qip_boltz
import run_local as base

J = Path(os.environ['J'])
out = Path(os.environ['OUTPUT'])
dev = 'cuda'


def output(name, obj):
    (out / (name + '.json')).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def validate_probs():
    # All 32 historical R49 probe files plus exact and neighboring grid values.
    grid = _grid(dev)
    maximum = [0., 0.]
    rows = 0
    def compare(z, r, rms, cut):
        nonlocal rows
        rows += z.numel()
        t = .6*rms
        x = (z/r.clamp_min(1e-30)).clamp(-1., 1.)
        for soft in (False, True):
            limit = 2.*rms if soft else cut
            gold = qip_boltz(z, r, limit, t) if soft else qip(z, r, limit, 8, True)
            got = check_prob(x, r, limit, t, grid, soft)
            diff = float((got-gold).abs().max())
            assert diff < 1e-10, (soft, diff)
            maximum[int(soft)] = max(maximum[int(soft)], diff)
    edges = torch.cat([grid, grid.new_ones(1)])
    x = torch.cat([edges+delta for delta in (0., 1.e-13, -1.e-13, 1.e-7, -1.e-7)])
    compare(x, torch.ones_like(x), torch.ones_like(x), x.clone())
    compare(torch.zeros_like(x), torch.zeros_like(x), torch.ones_like(x), torch.zeros_like(x))
    edge_n = rows
    for tag in ('m7','q7'):
        files = sorted((J.parent/'R49'/'results'/tag/'probes').glob('*.npz'))
        assert len(files) == 16
        for path in files:
            with np.load(path) as f:
                valid = np.isfinite(f['z'])
                def load(k):
                    v = f[k]
                    if v.ndim == 1:
                        v = np.broadcast_to(v[:,None,None], valid.shape)
                    return torch.tensor(v[valid], device=dev, dtype=torch.double)
                compare(load('z'), load('scale'), load('tail_rms'), load('cut'))
    res = dict(real_rows=rows-edge_n, edge_rows=edge_n, max_error_hard=maximum[0],
               max_error_boltzmann=maximum[1], gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, triton=triton.__version__)
    print('PROBABILITY_OK', res)
    output('probabilities', res)


def benchmark(tag, model, item, row):
    n, used = len(row['prefix']), len(row['suffix'])-1
    model.n = base.base.N = base.decode.N = base.model9.N = n
    base.base.H = n-352
    full = base.CompactDecode(model, rows=n, s_cap=128, use_shift=False)
    dst = base.CompactDecode(model, rows=480, s_cap=128, use_shift=True)
    tokens = torch.tensor(row['prefix'] + row['suffix'], device=dev)
    base.prefill(model, tokens[:-1], full, True, False)
    p = base.add_boltz_params(base.prepare_nolex_pools(tag, model, full, used, (128,)))[128]
    src = full.k.flatten(0, 1)
    old = json.loads((J/'results'/tag/'joint'/f'{item:03d}.json').read_bytes())
    assert old['id'] == row['id']
    expected = {(v['arm'],v['rep']):v for v in old['rows']}

    def read(idx):
        return base.gather(src, idx)

    def run(fn, arm, seed):
        torch.cuda.synchronize()
        start = time.perf_counter()
        pos, key, z, meta = fn(p, read, src, arm, seed)
        bias = base.compute_shift_r43(p, 's50', 'classical', z)
        chosen = base.pack_compact_nolex(p, full, dst, used, pos, key, bias)
        torch.cuda.synchronize()
        elapsed = 1e3*(time.perf_counter()-start)
        return elapsed, (pos,key,z,chosen), meta

    times = []
    for cycle in (-1, 0, 1):
        # Warm up all code paths on each shape, then alternate pair order.
        todo = [(a, rep) for a in ARMS for rep in (range(3) if cycle>=0 else [0])]
        random.Random(5107 + item*37 + cycle).shuffle(todo)
        for arm, rep in todo:
            record = expected[arm,rep]
            seed = record['seed']
            first = ((item+cycle+rep+ARMS.index(arm)) % 2 == 0)
            seq = [('original',base.select), ('optimized',select)]
            if not first:
                seq.reverse()
            res = {}
            for label, fn in seq:
                duration, values, meta = run(fn, arm, seed)
                if cycle <= 0:
                    packed = [a[:,:,:480+used].clone() for a in (dst.k, dst.v, dst.shift)]
                else:
                    packed = []
                res[label] = (duration, (*values,*packed), meta)
            (a, av, am), (b, bv, bm) = res['original'], res['optimized']
            assert am == bm
            for i, (x,y) in enumerate(zip(av,bv)):
                if not torch.equal(x,y):
                    raise AssertionError((tag,item,arm,rep,i,int((x!=y).sum()),'mismatch'))
            if cycle >= 0:
                times.append(dict(item=item, prefix=n, groups=p.G, arm=arm, seed_label=rep,
                                  cycle=cycle, original_first=first, original_ms=a, optimized_ms=b,
                                  original_R52_mask=base.digraw(av[3])==record['mask'],
                                  checked_positions=av[0].numel(), **am))
            del res, av, bv, packed, values
    print('REPLAY_OK', tag, item, len(times), sum(t['original_R52_mask'] for t in times))
    return times


@torch.inference_mode()
def main():
    with torch.cuda.stream(torch.cuda.Stream()):
        if sys.argv[1] == 'probs':
            validate_probs()
            return
        tag = sys.argv[1]
        rows = json.loads((J/'input'/(tag+'.json')).read_bytes())
        print('LOAD', tag, flush=True)
        model = base.Model(tag, 16384)
        data = []
        for i in (1, 2, 3):
            data.extend(benchmark(tag, model, i, rows[i]))
        output(tag, data)
        for arm in ARMS:
            selected = [s for s in data if s['arm']==arm]
            x,y = [median(s[k] for s in selected) for k in ('original_ms','optimized_ms')]
            print(tag, arm, x, y, x/y)
        print('PASS',tag)


if __name__ == '__main__':
    main()
