import unittest
from itertools import product

import numpy as np

from .geometry import physical_identity, registration_to_work_matrix, world_from_work
from .oracle import Component, analyze, cube_rotations, integer_best, overlap


class OracleTest(unittest.TestCase):
    def test_fft_known_transform_without_wrap(self):
        mask = np.ones((2, 3, 1), dtype=bool)
        a = np.eye(4)
        b = np.eye(4)
        b[:3, 3] = [3, -1, 2]
        source = Component(mask, a, np.array([.5, 1, 0]), 6)
        target = Component(mask, b, np.array([3.5, 0, 2]), 6)
        [result] = analyze([(source, target)], np.eye(4), [3, 3, 3])
        self.assertEqual(result["r4_integer"]["dice"], 1)
        self.assertEqual(result["r1_integer"]["dice"], 1)
        np.testing.assert_array_equal(np.array(result["r4_integer"]["matrix"])[:3, 3], [3, -1, 2])
        self.assertEqual(result["r5"]["dice"], result["r6"])
        self.assertEqual(result["diagnostic_grid_identity"]["dice"], 0)
        self.assertEqual(result["r4"]["original_fov_excluded_voxels"], 6)

    def test_weighted_common_translation_matches_direct_search(self):
        a = np.ones((2, 1, 1), dtype=bool)
        b = np.ones((1, 1, 1), dtype=bool)
        cases = [((a, np.array([0, 0, 0])), (a, np.array([4, 0, 0]))),
                 ((b, np.array([0, 0, 0])), (b, np.array([-3, 0, 0])))]
        linear = np.diag([.5, 1., 3.])
        expected = max((sum(2 * overlap((old[0], old[1] + shift), new)
                            / (old[0].sum() + new[0].sum()) for old, new in cases),
                        -np.linalg.norm(linear @ shift), tuple(shift))
                       for shift in map(np.array, product(range(-5, 6), (0,), (0,))))[2]
        np.testing.assert_array_equal(integer_best(cases, linear), expected)
        self.assertEqual(len(list(cube_rotations())), 24)

    def test_oblique_anisotropic_physical_map(self):
        props = {"bbox_used_for_cropping": [[3, 21], [8, 30], [2, 26]],
                 "shape_after_cropping_and_before_resampling": [18, 22, 24]}
        a = np.array([[0, -.9, .2, 90], [1.1, 0, 0, -10], [.1, .1, 2, 7], [0, 0, 0, 1]])
        shape = (36, 22, 48)
        work = world_from_work(a, props, shape, (0, 1, 2))
        rotated = a.copy()
        rotated[:3, 3] += np.array([1, 2, 3])
        target = world_from_work(rotated, props, shape, (0, 1, 2))
        g0 = registration_to_work_matrix(shape, (0, 31))
        g1 = registration_to_work_matrix(shape, (5, 36))
        phi = physical_identity(work @ g0, target @ g1)
        g = np.array([3., 21., 100., 1.])
        np.testing.assert_allclose(work @ g0 @ phi @ g, target @ g1 @ g, atol=1e-10)
        self.assertFalse(np.allclose(phi, np.eye(4)))
