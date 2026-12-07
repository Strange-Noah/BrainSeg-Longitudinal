"""Evaluate every interior voxel of a native RAS-mm pull field."""
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from synthmorph_cpu import field_data


def audit(field,affine):
    inverse=np.linalg.inv(affine[:3,:3]).astype(np.float32)
    samples = folds = extreme = 0
    minimum,maximum = float('inf'),float('-inf')
    for z in range(1,field.shape[2]-1):
        gradient = np.stack((field[2:,1:-1,z]-field[:-2,1:-1,z],
                             field[1:-1,2:,z]-field[1:-1,:-2,z],
                             field[1:-1,1:-1,z+1]-field[1:-1,1:-1,z-1]),axis=-1)
        jac = gradient @ (inverse*.5) + np.eye(3,dtype=np.float32)
        det = np.einsum('...i,...i->...',jac[...,0,:],np.cross(jac[...,1,:],jac[...,2,:]))
        minimum,maximum = min(minimum,float(det.min())),max(maximum,float(det.max()))
        samples += det.size
        folds += int(np.count_nonzero(det<=0))
        extreme += int(np.count_nonzero((det<.5)|(det>2.)))
    if not np.isfinite([minimum,maximum]).all() or samples==0:
        raise ValueError('Invalid Jacobian range or empty native interior')
    return dict(interior_voxels=samples, nonpositive=folds, fraction_extreme=extreme/samples,
                min=minimum,max=maximum)


if __name__=='__main__':
    root=Path(sys.argv[1])
    pair=int(sys.argv[2])
    output={}
    for direction,slot in [('history-to-current',pair),('current-to-history',pair-1)]:
        ref=nib.load(root/f'visit{slot}/T1c.nii.gz')
        path=root/f'R2-pair{pair}'/f'{direction}.nii.gz'
        output[direction]=audit(field_data(path,ref),ref.affine)
    (root/f'R2-pair{pair}'/'full-jacobian.json').write_text(json.dumps(output,allow_nan=False)+'\n')
    print(json.dumps(output),flush=True)
