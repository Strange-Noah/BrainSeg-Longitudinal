"""Official SynthMorph joint inference and bounded dense-field checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from resource import getrusage, RUSAGE_CHILDREN
import subprocess
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

WEIGHTS = {
    'synthmorph.affine.2.h5': '1ac5304b683036e5177f5b4ad38fa09fcbbe7883e742d6fa5bdaedd0e619ced6',
    'synthmorph.deform.3.h5': '95b367cd30788cc647e4704b650642fc1d70d7e419c20c04f1ba1b2902bc6536',
}


def field_data(path, reference):
    field = nib.load(path)
    if field.shape != (*reference.shape,3) or not np.allclose(field.affine, reference.affine, atol=1e-5):
        raise ValueError("Expected RAS displacement sampled on the target native grid")
    return np.asarray(field.dataobj,dtype=np.float32)


def pull_resample(data, source_affine, fixed_affine, shift, *, order):
    """Apply the target-native RAS-mm pull field in bounded axial slabs."""
    inverse = np.linalg.inv(source_affine)
    out = np.empty(shift.shape[:3],dtype=data.dtype)
    fixed_to_old = inverse @ fixed_affine
    x,y = np.meshgrid(np.arange(out.shape[0]),np.arange(out.shape[1]),indexing='ij')
    for z in range(out.shape[2]):
        xyz = np.stack((x,y,np.full_like(x,z)),axis=-1)
        sample = nib.affines.apply_affine(fixed_to_old,xyz) + shift[:,:,z] @ inverse[:3,:3].T
        out[:,:,z] = ndimage.map_coordinates(data,np.moveaxis(sample,-1,0),order=order,
                                             mode='constant',prefilter=False)
    return out


def measure(forward_pull, reverse_pull, moving, fixed):
    # Pull fields contain RAS-mm displacements on their respective target grids.
    # Sample internal points to avoid finite differences across FOV zero boundaries.
    lattice = [np.arange(2,size-2,4) for size in fixed.shape]
    voxels = np.column_stack([axis.ravel() for axis in np.meshgrid(*lattice,indexing='ij')])
    pts = tuple(voxels.T)
    shift = forward_pull[pts]
    if not np.isfinite(forward_pull).all() or not np.isfinite(reverse_pull).all():
        raise ValueError("Nonfinite SynthMorph field")
    derivative = np.stack(
        [(forward_pull[tuple((voxels+axis).T)]-forward_pull[tuple((voxels-axis).T)])/2
         for axis in np.eye(3,dtype=int)],axis=-1)
    jacobian = np.linalg.det(np.eye(3)+derivative @ np.linalg.inv(fixed.affine[:3,:3]))
    identity = nib.affines.apply_affine(fixed.affine,voxels)
    moved = nib.affines.apply_affine(np.linalg.inv(moving.affine),identity+shift)
    interior = np.logical_and(moved >= 1,moved < np.asarray(moving.shape)-1).all(axis=1)
    error = np.linalg.norm(shift[interior]+np.column_stack([
        ndimage.map_coordinates(reverse_pull[...,j],moved[interior].T,order=1,prefilter=False)
        for j in range(3)]),axis=1)
    return {
        'sampled_jacobian_points':len(jacobian), 'sampled_folds':int((jacobian<=0).sum()),
        'jacobian_quantiles':np.quantile(jacobian,[0,.01,.5,.99,1]).tolist(),
        'extreme_jacobian_fraction':float(np.mean((jacobian < .5)|(jacobian > 2.))),
        'inverse_points':len(error),
        'inverse_median_mm':float(np.median(error)) if len(error) else None,
        'inverse_p95_mm':float(np.quantile(error,.95)) if len(error) else None,
    }


def run(source,old,new,output):
    for name,expected in WEIGHTS.items():
        with (source/'models'/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError(f"Official weight fingerprint mismatch: {name}")
    output.mkdir(parents=True,exist_ok=True)
    forward, reverse = output/'history-to-current.nii.gz',output/'current-to-history.nii.gz'
    command=[str(source/'env/bin/python'),str(source/'cli.py'),'register','-m','joint',
             '-j','4','-r','0.5','-e','256','-n','7','-t',str(forward),'-T',str(reverse),
             str(old),str(new)]
    env=dict(os.environ,FREESURFER_HOME=str(source),CUDA_VISIBLE_DEVICES='-1',
             VXM_BACKEND='tensorflow',NEURITE_BACKEND='tensorflow',TF_USE_LEGACY_KERAS='1')
    started=time.monotonic()
    subprocess.run(command,env=env,check=True,timeout=1800)
    duration=time.monotonic()-started
    moving,fixed=nib.load(old),nib.load(new)
    report=measure(field_data(forward,fixed),field_data(reverse,moving),moving,fixed)
    report.update(fit_seconds=duration, peak_rss_raw=getrusage(RUSAGE_CHILDREN).ru_maxrss)
    (output/'geometry.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ('source','old','new','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.source,a.old,a.new,a.output)
