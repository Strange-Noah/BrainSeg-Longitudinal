"""Measure the frozen Axial loader's nearest-neighbor support on the working grid."""
import argparse
import json
from pathlib import Path

import nibabel as nib
from nibabel.orientations import axcodes2ornt, inv_ornt_aff, ornt_transform
from nibabel.spaces import vox2out_vox
import numpy as np
from scipy.ndimage import affine_transform

from runner import hash_file


def measure(reference, supports, spacing):
    ref = nib.load(reference)
    shape, ras = vox2out_vox((ref.shape, ref.affine), spacing)
    lps = ornt_transform(axcodes2ornt(('R','A','S')), axcodes2ornt(('L','P','S')))
    working = ras @ inv_ornt_aff(lps, shape)
    pull = np.linalg.inv(ref.affine) @ working
    result = {arm: {} for arm in ('P3','P4','P5')}
    combined = {arm: np.zeros(shape, bool) for arm in result}
    native = np.zeros(ref.shape, np.uint8)
    with np.load(supports, allow_pickle=False) as masks:
        for key in masks:
            arm, instance = key.split('_', 1)
            indices = masks[key]
            native.flat[indices] = 1
            effective = affine_transform(native, pull[:3,:3], pull[:3,3], shape, order=0)
            result[arm][instance] = int(np.count_nonzero(effective))
            combined[arm] |= effective != 0
            native.flat[indices] = 0
    return {'working_shape_xyz': list(shape), 'working_voxel_mm3': float(abs(np.linalg.det(working[:3,:3]))),
            'arms': {arm: {'union_nonzero': int(combined[arm].sum()), 'instance_nonzero': counts}
                     for arm, counts in result.items()}}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('reference','supports','run_config','freeze','output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    frozen = json.loads(args.freeze.read_bytes())
    for path, expected in ((args.reference, frozen['model']['T1c']),
                           (args.run_config, frozen['model']['run_config'])):
        if hash_file(path) != expected:
            raise ValueError('Working-grid input fingerprint mismatch')
    cfg = json.loads(args.run_config.read_bytes())
    spacing = (.70, .70, float(cfg['preprocessing']['working_spacing_mm'][2]))
    out = measure(args.reference, args.supports, spacing)
    args.output.write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')
