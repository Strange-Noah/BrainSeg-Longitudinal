import unittest
import numpy as np
from evaluator import distances, localize, mask_metrics, cache_identity
from replay import xyz, offset_vectors
from metro import point
from run_pilot import oracle


class ClosureCases(unittest.TestCase):
    def test_candidate_inside_far_from_centroid(self):
        matrix=np.eye(4)
        dc,ds,dn=distances([[0,0,0]],[np.c_[np.arange(20),np.zeros((20,2))]],matrix)
        self.assertGreater(dc[0,0],5)
        self.assertEqual(ds[0,0],0)
        self.assertGreater(dn[0,0],1)

    def test_rematch_when_primary_disappears(self):
        dc=np.array([[0.],[1.]])
        overlap=dc<2
        score=point(np.array([.4,.9]),.8,dc,overlap,np.array([True,False]))
        self.assertEqual(score['fixed']['tp'],0)
        self.assertEqual(score['distance']['pairs'],[[1,0]])
        tied=point(np.array([.9,.9]),.9,dc,overlap,np.array([True,False]))
        self.assertEqual(tied['distance']['tp']+tied['distance']['fp'],2)

    def test_single_roi_differs_from_union(self):
        out=localize({1:np.array([[3,3,3]]),2:np.array([[7,3,3]])},
                     {1:np.array([[3,3,3],[7,3,3]])},np.eye(4),(11,11,11))
        self.assertEqual(out['roi']['1']['best'],[.5])
        self.assertEqual(out['roi']['1']['union'],[1.])
        self.assertEqual(out['roi']['1']['paired']['1.0'],[])
        empty=localize({}, {}, np.eye(4),(5,5,5))
        self.assertIsNone(empty['roi']['1']['support'])

    def test_oblique_direction_and_rounding(self):
        aff=np.array([[0.,-2.,0.,8.],[1.,0.,0.,0.],[0.,0.,3.,0.],[0.,0.,0.,1.]])
        points=np.array([[2,2,2]])
        moved,rendered,lost=xyz(points,aff,[-2.,0.,0.],(6,6,6))
        self.assertEqual(moved.tolist(),[[2,3,2]])
        self.assertEqual(rendered.tolist(),[-2.,0.,0.])
        self.assertEqual(lost,0)
        self.assertEqual(len(offset_vectors()),33)
        _,q,_=xyz(points,aff,[-.7,0,0],(6,6,6))
        self.assertGreater(np.linalg.norm(q-[-.7,0,0]),0)

    def test_surface_affine_and_empty(self):
        p=np.zeros((5,5,5),bool)
        p[2,2,2]=True
        q=np.roll(p,1,axis=0)
        aff=np.array([[0.,-1.,0.,0.],[2.,0.,0.,0.],[0.,0.,3.,0.],[0.,0.,0.,1.]])
        m=mask_metrics(p,q,aff)
        self.assertAlmostEqual(m['hd95_mm'],2.)
        self.assertEqual(m['nsd_2mm'],1.)
        self.assertEqual(m['relative_volume_error'],0.)
        self.assertIsNone(mask_metrics(p,np.zeros_like(p),aff)['assd_mm'])

    def test_oracle_preserves_unlinked_history(self):
        from types import SimpleNamespace
        source={1:np.array([[1,1,1]]),2:np.array([[4,4,4]])}
        gt={3:np.array([[2,2,2]])}
        for exact in (False,True):
            out=oracle(SimpleNamespace(affine=np.eye(4)),source,gt,{1:3},exact)
            self.assertEqual(out.tolist(),[[2,2,2],[4,4,4]])

    def test_fingerprinted_cache_condition(self):
        keys=('manifest','visit','checkpoint','precision','preprocessing','history','transform','condition','source')
        metadata=dict.fromkeys(keys,'v1')
        self.assertNotEqual(cache_identity(metadata),cache_identity({**metadata,'condition':'MRI-only'}))
        with self.assertRaises(ValueError):
            cache_identity({**metadata,'history':None})


if __name__=='__main__':
    unittest.main()
