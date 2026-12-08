"""Candidate-centered frozen Hessian responses on Kaile's working grid."""
import json
from pathlib import Path
import sys
import time

import nibabel as nib
from nibabel.spaces import vox2out_vox
from nibabel.orientations import inv_ornt_aff
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch

from compare import probability
from run_pilot import load_visit, groups
from evaluator import world
from hessian_prior import shape_features
from ucsd_bmets_metseg import RAS_TO_LPS, normalize_nonzero, resample_xyz

SPACING=(.70,.70,1.)


def run(root,cache,i):
    start=time.monotonic()
    ref,_,labels,_=load_visit(root,cache,i)
    roi=groups(labels)
    if not roi:
        return dict(seconds=time.monotonic()-start,features={})
    shape,base=vox2out_vox((ref.shape,ref.affine),SPACING)
    affine=base @ inv_ornt_aff(RAS_TO_LPS,shape)
    raw=ref.get_fdata(dtype=np.float32)
    aligned=normalize_nonzero(resample_xyz(raw,ref.affine,shape,affine,order=1),'Phase III features')
    brain=raw!=0
    edge=brain&~ndimage.binary_erosion(brain)
    distance=cKDTree(world(np.argwhere(edge),ref.affine))
    history=None
    if i in (1,3,4):
        old=nib.load(root/f'visit{i-1}/T1c.nii.gz')
        history=probability(cache,i-1,old)
    anatomy=np.asarray(nib.load(root/f'visit{i}/anatomy.nii.gz').dataobj)
    result={}
    for key,v in roi.items():
        center=v.mean(0)
        physical=world(center,ref.affine)
        center_work=np.floor(world(physical,np.linalg.inv(affine))+.5).astype(int)
        center_work=np.clip(center_work,0,np.asarray(shape)-1)
        lower=np.maximum(center_work-14,0)
        upper=np.minimum(center_work+15,shape)
        slices=tuple(slice(a,b) for a,b in zip(lower,upper))
        image=np.moveaxis(aligned[slices],-1,0)
        t,b=shape_features(image,(1.,.7,.7),torch.device('cpu'))
        x,y,z=center_work-lower
        hist=None
        if history:
            p,support=history
            q=support[tuple(v.T)]
            if q.any():
                hv=p[tuple(v.T)][q]
                hist=dict(peak=float(hv.max()),mean=float(hv.mean()),support_fraction=float(q.mean()))
        k=tuple(np.floor(center+.5).astype(int))
        result[key]=dict(tube=float(t[z,x,y]),blob=float(b[z,x,y]),
                         brain_surface_center_mm=float(distance.query(physical)[0]),
                         history_probability=hist,anatomy_label=int(anatomy[k]))
    return dict(seconds=time.monotonic()-start,features=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    root,cache=map(Path,sys.argv[1:3])
    for i in map(int,sys.argv[3:]):
        d=run(root,cache,i)
        (root/f'v2-features-{i}.json').write_text(json.dumps(d,allow_nan=False)+'\n')
        print(f'Features {i}, {len(d["features"])} candidates, {d["seconds"]:.1f}s',flush=True)
