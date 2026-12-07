import numpy as np
from rigid import fit, fit_landmarks, matrix, normalize, warp

xyz = np.indices((48, 45, 42), dtype=float)
image = sum(np.exp(-sum(((axis-location)/width)**2 for axis,location,width in zip(xyz,p,s)))
            for p,s in [((14,20,22),(5,4,8)),((31,26,12),(3,8,4)),((22,13,29),(7,3,5))])
image[image < .01] = 0
affine = matrix(np.array([0., 0., 12., 0., 0., 0.]), np.zeros(3)) @ np.diag([1.,1.2,1.6,1.])
label = image > .5
assert np.array_equal(warp(label, affine, affine, label.shape, np.eye(4), order=0), label)
known = matrix(np.array([0., 0., 0., 2., -1., 2.]), np.zeros(3))
moving = warp(image, affine, affine, image.shape, known, order=1)
actual, _ = fit(normalize(image), normalize(moving), affine, affine)
assert np.linalg.norm(actual[:3, 3]-known[:3, 3]) < 1.2, actual
landmarks = np.array([[0.,0.,0.],[7.,1.,0.],[2.,6.,4.],[3.,4.,10.]])
expected = matrix(np.array([1., 2., -1., .8, .6, 1.]), landmarks.mean(0))
mapped = landmarks @ expected[:3,:3].T + expected[:3,3]
estimated = fit_landmarks(landmarks[:3], mapped[:3])
assert np.allclose(estimated, expected)  # fourth point was held out
assert np.allclose(estimated @ np.linalg.inv(estimated), np.eye(4))
print("R0 oblique identity, R1 known shift, R3 rigid and held-out landmark: PASS")

import nibabel as nib
from synthmorph_cpu import measure
small = nib.Nifti1Image(np.zeros((12,13,14)),affine)
forward = np.zeros((*small.shape,3), np.float32)
forward[...,0] = .5
diagnostic = measure(forward,-forward,small,small)
assert diagnostic['sampled_folds'] == 0
assert np.allclose(diagnostic['jacobian_quantiles'],1)
assert diagnostic['inverse_p95_mm'] < 1e-7
print("RAS dense-pull Jacobian and inverse diagnostics: PASS")
from synthmorph_cpu import pull_resample
labels = np.zeros(small.shape,bool)
labels[4:7,5:8,5:9] = True
uniform_pull = np.broadcast_to(affine[:3,0],(*small.shape,3))
assert np.array_equal(pull_resample(labels,affine,affine,uniform_pull,order=0),
                      warp(labels,affine,affine,small.shape,
                           matrix(np.r_[np.zeros(3),-affine[:3,0]],np.zeros(3)),order=0))
print("Oblique physical pull agrees with rigid affine remap: PASS")
