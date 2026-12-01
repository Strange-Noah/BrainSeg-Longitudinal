import unittest

import nibabel as nib
import numpy as np

from .reference import extended, native_pair, pack_visit
from experiments.lesionlocator_benchmark.baseline import describe, instances


class ReferenceTest(unittest.TestCase):
    def test_native_identity_and_gap(self):
        raw = np.zeros((8, 8, 8), np.uint8)
        raw[1, 1, 1] = raw[1, 2, 1] = raw[5, 5, 5] = 3
        later = raw.copy()
        later[1] = 0
        later[2, 2, 2] = 3
        affine = np.array([[0, -2, 0, 4], [1, 0, 0, 7], [0, 0, 3, 12], [0, 0, 0, 1]])
        old, new = instances(raw), instances(later)
        image = nib.Nifti1Image(raw, affine)
        a, b = dict(exam="a", instances=describe(old, affine)), dict(exam="b", instances=describe(new, affine))
        pack_visit(old, a["instances"], affine)
        self.assertEqual(a["instances"][0]["volume_mm3"], 12)
        result = native_pair(a, b, old, new, image, image)
        self.assertEqual(result["strict"], [(2, 2)])
        self.assertEqual(result["l0_voxels"], [2, 1])

    def test_extended_locks_anchors_and_rejects_ambiguity(self):
        values = np.zeros((3, 3, 3))
        values[:, :, 2] = 1
        values[1, 2, 0] = 1
        values[2, 1, 0] = 1
        pair = {"strict": [[1, 1]]}
        freeze = {"margin": .1, "scales": [1, 1], "limits": [2, 2]}
        self.assertEqual([(i, j) for i, j, _ in extended(pair, values, freeze)], [(2, 2), (3, 3)])
        values[:, :, 0] = 0
        self.assertEqual(extended(pair, values, freeze), [])
        self.assertEqual(extended(pair, values, dict(freeze, margin=None)), [])
