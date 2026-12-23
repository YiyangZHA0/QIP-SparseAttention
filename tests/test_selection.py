"""No model weights, internet, or external prompts needed."""
import unittest

import torch
from qip_sparse_attention import choose, prepare, select
from qip_sparse_attention.selector import ARMS


def case(dev, n, zero=False):
    gen = torch.Generator(device=dev).manual_seed(71)
    keys = torch.randn((2,n,128), generator=gen, device=dev, dtype=torch.bfloat16)
    q = torch.randn((2,8,128), generator=gen, device=dev, dtype=torch.bfloat16)
    if zero:
        keys.zero_()
        q.zero_()
    p = prepare(keys, q, [1.5, 1.6])
    def read(i):
        return keys.gather(1, i[...,None].expand(-1,-1,128))
    return keys, q, p, read


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_quota_and_bounds(self):
        for n in [1632, 1821]:
            k, q, p, read = case('cpu', n)
            for arm in ARMS:
                with self.subTest(n=n, arm=arm):
                    pos, keys, scores, m = select(p, read, k, arm, 35)
                    self.assertTrue(torch.equal(keys, read(pos)))
                    self.assertTrue(((pos >= 32) & (pos < n-320)).all())
                    self.assertTrue(((pos-32) % 128 == torch.arange(128)).all())
                    self.assertTrue(torch.isfinite(scores).all())
                    self.assertEqual(m['ideal'], p.G*(960 if arm=='C6' else 864))
                    self.assertEqual(m['quantum_retries']+m['classical_retries'], 96*p.G)
                    if arm in ('CC','C6'):
                        self.assertEqual(m['source'],m['ideal'])
                    if arm in ('CA','CI','CR'):
                        self.assertEqual(m['quantum_retries'], 48*p.G)

    def test_determinism_and_anchors(self):
        keys, q, _, _ = case('cpu', 1649, zero=True)
        for arm in ['QQ','CQ','CA']:
            a = choose(keys,q,1.5,arm,809)
            b = choose(keys,q,1.5,arm,809)
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(tuple(a.shape),(2,480))
            self.assertTrue((a[:,1:]>a[:,:-1]).all())
            self.assertTrue((a[:,:32]==torch.arange(32)).all())
            self.assertTrue((a[:,-320:]==torch.arange(1329,1649)).all())

    def test_reject_malformed(self):
        k,q,p,read = case('cpu', 1701)
        for args in ((k[:,:100],q,1.), (k,q[:1],1.), (k,q,[1,2,3])):
            self.assertRaises(ValueError,prepare,*args)
        self.assertRaises(ValueError,select,p,read,k,'XX',1)
        self.assertRaises(ValueError,select,p,read,k,'QQ',1,backend='triton')

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA and Triton')
    def test_gpu_reference(self):
        for n,zero in [(1821,False),(1632,True)]:
            k, _, p, read = case('cuda',n,zero)
            for arm in ARMS:
                a = select(p,read,k,arm,998,backend='torch')
                b = select(p,read,k,arm,998,backend='triton')
                for x,y in zip(a[:3],b[:3]):
                    self.assertTrue(torch.equal(x,y), (n,arm))
                self.assertEqual(a[3],b[3])


if __name__=='__main__':
    unittest.main()
