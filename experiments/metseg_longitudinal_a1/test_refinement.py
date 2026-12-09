import tempfile
from pathlib import Path
import unittest
import nibabel as nib
import numpy as np
from refinement_prompts import footprint, generate, render
from refinement_score import correction, following, run
from runner import hash_file


class Refinement(unittest.TestCase):
    def test_physical_morphology_and_tiny_fallback(self):
        aff=np.diag([.5,1.0,2.0,1.0])
        kernel=footprint(aff,1)
        self.assertFalse(kernel[kernel.shape[0]//2,kernel.shape[1]//2,0])
        lab=np.zeros((18,13,11),np.int32)
        lab[4,4,4]=1
        lab[10:15,5:9,5:8]=2
        p3,children,audit=render(lab,aff,'P3')
        self.assertEqual(audit['instances'][1]['status'],'erosion_not_applicable')
        self.assertFalse(audit['instances'][1]['eligible'])
        self.assertEqual(len(children[1]),1)
        self.assertLess(len(children[2]),int((lab==2).sum()))
        p4,_,_=render(lab,aff,'P4')
        self.assertGreater(int(p4.sum()),int((lab>0).sum()))

    def test_ras_shift_not_voxel_x_and_following(self):
        aff=np.array([[0.,-1.,0.,0.],[.5,0.,0.,0.],[0.,0.,2.,0.],[0.,0.,0.,1.]])
        lab=np.zeros((12,12,12),np.int32)
        lab[6,6,6]=1
        mask,_,audit=render(lab,aff,'P5')
        self.assertTrue(mask[6,4,6])
        self.assertEqual(audit['instances'][1]['actual_ras_mm'],[2.,0.,0.])
        ans=following(np.array([2.,0.,0.]),np.array([1.,2.,0.]))
        self.assertEqual(ans,{'alpha':.5,'e_perp_mm':2.})
        self.assertIsNone(following(np.zeros(3),np.zeros(3))['alpha'])

    def test_synthetic_complete_scoring_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shape=(16,16,16)
            gt=np.zeros(shape,np.uint8)
            gt[5:8,5:8,5:8]=3
            exact=(gt==3).astype(np.uint8)
            for name,data in (('gt',gt),('reference',np.zeros(shape,np.uint8)),('exact',exact)):
                nib.save(nib.Nifti1Image(data,np.eye(4)),root/f'{name}.nii.gz')
            generate(root/'gt.nii.gz',root/'reference.nii.gz',root/'exact.nii.gz',root)
            def record(name):
                p=root/name
                return {'path':str(p),'sha256':hash_file(p)}
            archives={}
            for arm in ('P0','P2','P3','P4','P5'):
                detected=np.roll(exact,1,axis=0) if arm=='P5' else exact
                np.savez(root/f'{arm}.npz',shape=shape,pos=np.arange(exact.size),affine=np.eye(4),
                         logit=np.where(detected.ravel()>0,15.,-10.))
                archives[arm]=record(f'{arm}.npz')
            data=run(dict(reference=record('reference.nii.gz'),gt=record('gt.nii.gz'),
                geometry=record('REFINEMENT_GEOMETRY_PRIVATE.json'),supports=record('REFINEMENT_SUPPORT_PRIVATE.npz'),
                archives=archives,strata={'1':'normal_axial'},prompts={k:record(f'{k}.nii.gz') for k in ('P3','P4','P5')}))
            self.assertAlmostEqual(data['P5']['lesions'][1]['following']['alpha'],.5)
            self.assertEqual(data['P3']['lesions'][1]['R_missing']['delta'],0.)
            self.assertEqual(data['P4']['lesions'][1]['R_reject']['delta'],0.)
            self.assertEqual(data['P3']['strata']['common_detected']['lesions'],1)

    def test_p0_common_missing_excess_regions_and_null_denominator(self):
        base,arm=np.array([0,1,0,1],bool),np.array([1,0,0,1],bool)
        missing,excess=np.array([1,0,0,0],bool),np.array([0,1,1,0],bool)
        scores=correction(base,arm,missing,excess)
        self.assertEqual(scores['R_missing']['delta'],1.)
        self.assertEqual(scores['R_reject']['delta'],.5)
        self.assertIsNone(correction(base,arm,np.zeros_like(missing),excess)['R_missing']['delta'])

    def test_excess_distinguishes_background_and_other_lesions(self):
        base=np.array([False,True,False])
        arm=np.array([True,False,True])
        missing=np.array([True,False,False])
        background=np.array([False,True,False])
        other=np.array([False,False,True])
        scores=correction(base,arm,missing,background|other,background=background,other=other)
        self.assertEqual(scores['R_reject']['delta'],0.)
        self.assertEqual(scores['R_reject_background']['delta'],1.)
        self.assertEqual(scores['other_lesion_occupancy']['delta'],1.)
        self.assertEqual(scores['R_reject_background']['region_n'],1)
        self.assertEqual(scores['other_lesion_occupancy']['region_n'],1)


if __name__=='__main__':
    unittest.main()
