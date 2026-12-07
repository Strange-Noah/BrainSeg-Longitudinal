import unittest
import numpy as np
from evaluate_lcs import classification, localization, match, segmentation, volume_change, world
from scipy import ndimage


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        self.aff=np.diag([2.,1.,3.,1.])
        self.mask=np.zeros((9,9,9),bool)
        self.mask[4,4,4]=1

    def test_distance_and_roi(self):
        a=world([[4,4,4]],self.aff)
        b=world([[5,4,4]],self.aff)
        self.assertEqual(match(a,b,2)[0],[(0,0,2.)])
        self.assertEqual(match(a,b,1.99)[0],[])
        result=localization(a,[b],self.aff,self.mask.shape)
        self.assertEqual(result['minimum_grid_radius_for_90pct'],[2])
        self.assertGreater(result['radii']['2']['search_mm3'],6)

    def test_duplicates_and_merge(self):
        pair,edges=match([[0,0,0],[1,0,0]],[[0,0,0]],5)
        self.assertEqual(len(pair),1)
        self.assertEqual(edges.sum(),2)
        pair,edges=match([[0,0,0]],[[0,0,0],[1,0,0]],5)
        self.assertEqual((len(pair),int(edges.sum())),(1,2))
        masks=np.zeros((6,6,6),bool)
        masks[1,1,1]=masks[2,2,2]=True
        self.assertEqual(ndimage.label(masks,structure=np.ones((3,3,3),bool))[1],1)
        masks[2,2,2]=False
        masks[4,4,4]=True
        self.assertEqual(ndimage.label(masks,structure=np.ones((3,3,3),bool))[1],2)

    def test_missed_and_empty(self):
        result=localization([],[[[0,0,0]]],self.aff,self.mask.shape)
        self.assertEqual(result['minimum_grid_radius_for_90pct'],[None])
        score=classification([False],[.5],0,1,[.4])
        self.assertIsNone(score['auc'])
        self.assertIsNone(score['ap'])
        self.assertEqual(score['fixed'][0]['fp_per_visit'],1)

    def test_counts_and_fixed_classification(self):
        data=classification([True,False,True],[.8,.8,.4],3,2,[.9,.8,.4])
        self.assertEqual(data['pool_tp'],2)
        for row in data['fixed']:
            self.assertEqual(row['tp']+row['fn'],3)
            self.assertAlmostEqual(row['sensitivity'],data['pool_sensitivity']*row['conditional_recall'])
        self.assertEqual([(x['tp'],x['fp']) for x in data['fixed']],[(0,0),(1,1),(2,1)])

    def test_same_center_different_masks(self):
        a=self.mask.copy()
        a[3,4,4]=a[5,4,4]=True
        self.assertTrue(np.allclose(np.argwhere(a).mean(0),np.argwhere(self.mask).mean(0)))
        z=segmentation(a,self.mask,self.aff)
        self.assertAlmostEqual(z['dice'],.5)
        self.assertAlmostEqual(z['signed_volume_mm3'],12)
        self.assertGreater(z['hd95_mm'],0)
        self.assertGreater(z['assd_mm'],0)
        self.assertLess(z['surface_dice'],1)
        self.assertEqual(segmentation(a,a,self.aff)['surface_dice'],1)
        self.assertIsNone(segmentation(a,np.zeros_like(a),self.aff)['hd95_mm'])
        self.assertEqual(volume_change(segmentation(a,a,self.aff),z)['absolute_mm3'],12)


if __name__=='__main__':
    unittest.main()
