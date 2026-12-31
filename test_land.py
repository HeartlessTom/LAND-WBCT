"""Small artificial fixtures only. No private training configuration required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis import (analyze, collapse, fraction, join, mask_metrics, paired,
                      segmentation, sensitivity)
from localize import splits
from roi import fit_bounds, largest, crop


class TestLand(unittest.TestCase):
    def setUp(self):
        toy = [('a','none',.8), ('a','none',.2), ('b','none',.1),
               ('c','I',.7), ('d','II',.9)]
        self.rows = [dict(patient=key, exam=str(i), type=t, score=v)
                     for i,(key,t,v) in enumerate(toy)]
        self.demo = dict(threshold=.6,seed=42,replicates=8,paired_replicates=8)

    def test_repeat_and_delete(self):
        pts = collapse(self.rows)
        self.assertEqual(len(pts),4)
        self.assertEqual(pts[0]['score'],.8)
        result = sensitivity(pts,.6)
        self.assertEqual(result['auc'],.75)
        self.assertEqual(result['delete_one_range']['auc'],[.5,1.])
        self.assertEqual(result['accuracy']['count'],3)

    def test_fixed_scores(self):
        initial = [dict(r) for r in self.rows]
        initial[-1]['type'] = 'none'
        r = analyze(self.rows,self.rows,self.demo,initial)
        self.assertEqual(r['reference_change']['flagged_among_changes'],1)
        self.assertEqual(r['initial']['sensitivity']['total'],1)
        self.assertEqual(r['sensitivity']['total'],2)
        self.assertIsNone(fraction(0,0)['value'])
        with self.assertRaises(ValueError):
            join(self.rows,self.rows[:-1])

    def test_three_denominators(self):
        toy = [dict(r,p_I=0.,p_II=1.,p_III=0.) for r in self.rows]
        toy[-2].update(score=.2,p_I=1.,p_II=0.)
        r = analyze(toy,toy,self.demo)
        self.assertEqual(r['conditional']['accuracy']['total'],1)
        self.assertEqual(r['end_to_end_positive']['value'],.5)
        self.assertEqual(r['bypass']['accuracy']['value'],1.)

    def test_paired(self):
        rows = [dict(patient=str(i),label=i%2,fold=i//2,seed='sample',
                     a=1-i%2,b=i%2) for i in range(4)]
        self.assertEqual(paired(rows,self.demo)['percentile95'],[1.,1.])

    def test_fold_leakage(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)/'toy.csv'
            source.write_text('exam,patient,fold\ne1,p,0\ne2,p,1\n')
            with self.assertRaises(ValueError):
                splits(source)
            source.write_text('exam,patient,fold\ne1,p,0\ne2,q,1\n')
            self.assertEqual(splits(source)[1]['val'],['e2'])

    def test_geometry(self):
        v = np.zeros((7,7,7),bool)
        v[1:4,1:4,1:4] = True
        w = v.copy()
        w[-1,-1,-1] = True
        self.assertTrue(np.array_equal(largest(w),v))
        self.assertEqual(mask_metrics(v,v,(1,1,1)),[1.,1.,0.,0.])
        sample = (v.astype(float),np.array([2,2,2]),v)
        pars = dict(directional_margin_mm=0.,spacing_mm=1.)
        bounds = fit_bounds([sample],pars)
        box, hits = crop(sample,bounds,pars)
        self.assertEqual(box.shape,(3,3,3))
        self.assertTrue(all(h.all() for h in hits))

    def test_equal_participant_weight(self):
        rows = [dict(patient=p,exam=str(i),dice=d,iou=d,hd95_mm=0,assd_mm=0)
                for i,(p,d) in enumerate([('a',1),('a',1),('b',0)])]
        self.assertEqual(segmentation(rows,self.demo)['means']['dice'],.5)

    def test_attention(self):
        import torch
        from pipeline import attention_loss
        w = [torch.tensor([.25,.75],requires_grad=True) for _ in range(3)]
        t = [np.array([False,True]) for _ in range(3)]
        loss = attention_loss(w,t,1e-5)
        self.assertAlmostEqual(loss.item(),-np.log(.75),places=6)
        loss.backward()
        self.assertIsNotNone(w[0].grad)
        self.assertEqual(attention_loss(w,None,1e-5).item(),0.)


if __name__ == '__main__':
    unittest.main()

