import unittest

import torch

from qip_sparse_attention import choose, compact


class Cache(unittest.TestCase):
    def test_alignment(self):
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(71)
        k, v = torch.randn((2, 2, 2087, 128), generator=gen).bfloat16()
        q = torch.randn((2, 8, 128), generator=gen)
        for arm in ("CC", "CQ", "CA", "QQ"):
            pos, kc, vc, shift, info = compact(k, v, q, 1.5, arm, 1)
            self.assertTrue(torch.equal(pos, choose(k,q,1.5,arm,1)))
            for x, xc in ((k,kc), (v,vc)):
                self.assertTrue(torch.equal(x.gather(1, pos[...,None].expand(-1,-1,128)), xc))
            self.assertEqual(int((shift>0).sum()), 2*128)
            self.assertTrue(torch.all(shift[:,:32]==0))
            self.assertTrue(torch.all(shift[:,-320:]==0))
            widths = (k.shape[1]-352+127 - (pos[:,32:-320]-32)%128)//128
            self.assertTrue(torch.equal(shift[:,32:-320], (.5*widths.double().log()).bfloat16()))
            self.assertEqual(info['ideal'],2*864)
        self.assertRaises(ValueError, compact, k, v[:1], q, 1.5)
