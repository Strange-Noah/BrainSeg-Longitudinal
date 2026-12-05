"""3D shape priors for the 2.5D Met-Seg model: Hessian tube (vessel) and blob measures.

Enhancing vessels look like bright dots on an axial slice, the same as a small metastasis; in 3D
a vessel is a tube (two strong negative curvatures, one weak) while a metastasis is a blob (three
strong negative curvatures). Both measures are computed on the working-grid T1c volume with
scale-normalised Gaussian derivatives (sigma in mm, anisotropic voxels handled), then the maximum
over scales is taken:

    tube = (1 - exp(-Ra^2 / 2a^2)) * exp(-Rb^2 / 2b^2) * (1 - exp(-S^2 / 2c^2))   (Frangi, bright)
    blob = (1 - exp(-Rb^2 / 2b^2)) * (1 - exp(-S^2 / 2c^2))                      (all three < 0)

with |l1| <= |l2| <= |l3|, Ra = |l2|/|l3|, Rb = |l1|/sqrt(|l2 l3|), S = ||l||. Runs on GPU (or CPU)
in Z chunks so memory stays small. Also: GPU binary dilation and brain-surface band helpers.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

SIGMAS_MM = (0.7, 1.4, 2.8)
ALPHA, BETA, C = 0.5, 0.5, 0.5


def _kernels(sigma, device):
    radius = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return radius, (g, -x / sigma ** 2 * g, (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * g)


def _conv(volume, kernel, axis):
    """1D convolution of a (1, 1, Z, X, Y) tensor along spatial axis 0, 1 or 2, zero padding."""
    shape = [1, 1, 1, 1, 1]
    shape[2 + axis] = kernel.numel()
    padding = [0, 0, 0]
    padding[axis] = kernel.numel() // 2
    return F.conv3d(volume, kernel.flip(0).view(shape), padding=padding)


def _eigenvalues(a, b, c, d, e, f):
    """Eigenvalues of [[a, b, c], [b, d, e], [c, e, f]] elementwise (trigonometric method)."""
    q = (a + d + f) / 3
    p1 = b * b + c * c + e * e
    p2 = (a - q) ** 2 + (d - q) ** 2 + (f - q) ** 2 + 2 * p1
    p = torch.sqrt(p2 / 6).clamp_min(1e-12)
    ba, bd, bf = (a - q) / p, (d - q) / p, (f - q) / p
    bb, bc, be = b / p, c / p, e / p
    det = ba * (bd * bf - be * be) - bb * (bb * bf - be * bc) + bc * (bb * be - bd * bc)
    phi = torch.acos((det / 2).clamp(-1, 1)) / 3
    e1 = q + 2 * p * torch.cos(phi)
    e3 = q + 2 * p * torch.cos(phi + 2 * math.pi / 3)
    e2 = 3 * q - e1 - e3
    values = torch.stack((e1, e2, e3))
    order = values.abs().argsort(dim=0)
    return torch.gather(values, 0, order)  # sorted by magnitude, |l1| <= |l2| <= |l3|


def _measures(l1, l2, l3):
    eps = 1e-12
    s2 = l1 ** 2 + l2 ** 2 + l3 ** 2
    structure = 1 - torch.exp(-s2 / (2 * C ** 2))
    ra = l2.abs() / (l3.abs() + eps)
    rb = l1.abs() / (torch.sqrt((l2 * l3).abs()) + eps)
    tube = (1 - torch.exp(-ra ** 2 / (2 * ALPHA ** 2))) * torch.exp(-rb ** 2 / (2 * BETA ** 2)) * structure
    blob = (1 - torch.exp(-rb ** 2 / (2 * BETA ** 2))) * structure
    tube = torch.where((l2 < 0) & (l3 < 0), tube, torch.zeros_like(tube))
    blob = torch.where((l1 < 0) & (l2 < 0) & (l3 < 0), blob, torch.zeros_like(blob))
    return tube, blob


@torch.no_grad()
def shape_features(volume, spacing_zxy, device, sigmas_mm=SIGMAS_MM, chunk=32):
    """volume: (Z, X, Y) float32 numpy (normalised T1c, zero outside brain) -> (tube, blob) float32."""
    depth = volume.shape[0]
    full = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))
    tube_out = torch.zeros(volume.shape, dtype=torch.float32)
    blob_out = torch.zeros(volume.shape, dtype=torch.float32)
    kernels = []
    for sigma in sigmas_mm:
        per_axis = [_kernels(sigma / s, device) for s in spacing_zxy]
        kernels.append((sigma, per_axis))
    halo = max(r for _, axes in kernels for r, _ in axes[:1])
    for start in range(0, depth, chunk):
        stop = min(depth, start + chunk)
        lo, hi = max(0, start - halo), min(depth, stop + halo)
        block = full[lo:hi].to(device)[None, None]
        best_tube = torch.zeros((hi - lo, *volume.shape[1:]), device=device)
        best_blob = torch.zeros_like(best_tube)
        for sigma, ((_, gz), (_, gx), (_, gy)) in kernels:
            sz, sx, sy = spacing_zxy
            along_z = [_conv(block, gz[o], 0) for o in range(3)]
            def second(oz, ox, oy):
                return _conv(_conv(along_z[oz], gx[ox], 1), gy[oy], 2)[0, 0]
            scale = sigma ** 2
            hzz = second(2, 0, 0) * scale / (sz * sz)
            hxx = second(0, 2, 0) * scale / (sx * sx)
            hyy = second(0, 0, 2) * scale / (sy * sy)
            hzx = second(1, 1, 0) * scale / (sz * sx)
            hzy = second(1, 0, 1) * scale / (sz * sy)
            hxy = second(0, 1, 1) * scale / (sx * sy)
            l1, l2, l3 = _eigenvalues(hzz, hzx, hzy, hxx, hxy, hyy)
            tube, blob = _measures(l1, l2, l3)
            best_tube = torch.maximum(best_tube, tube)
            best_blob = torch.maximum(best_blob, blob)
            del along_z, hzz, hxx, hyy, hzx, hzy, hxy, l1, l2, l3, tube, blob
        brain = block[0, 0] != 0
        keep = slice(start - lo, start - lo + (stop - start))
        tube_out[start:stop] = (best_tube * brain)[keep].cpu()
        blob_out[start:stop] = (best_blob * brain)[keep].cpu()
    return tube_out.numpy(), blob_out.numpy()


@torch.no_grad()
def dilate(mask, radius_mm, spacing_zxy, device):
    """Binary dilation of a (Z, X, Y) bool numpy mask with a box of +-radius_mm per axis."""
    if not mask.any():
        return mask.copy()
    k = [2 * max(1, int(round(radius_mm / s))) + 1 for s in spacing_zxy]
    out = torch.from_numpy(mask.astype(np.float16 if device.type == "cuda" else np.float32)).to(device)[None, None]
    for axis, n in enumerate(k):  # a box max filter is separable: three 1D passes, same result
        size, pad = [1, 1, 1], [0, 0, 0]
        size[axis], pad[axis] = n, n // 2
        out = F.max_pool3d(out, kernel_size=size, stride=1, padding=pad)
    return out[0, 0].bool().cpu().numpy()


def surface_band(brain, depth_mm, spacing_zxy, device):
    """Brain voxels within ~depth_mm of the brain boundary (box erosion)."""
    return brain & dilate(~brain, depth_mm, spacing_zxy, device)
