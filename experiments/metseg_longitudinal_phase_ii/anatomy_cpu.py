"""Frozen Anatomy inference with original MR preprocessing and CPU execution."""
from pathlib import Path
from types import SimpleNamespace
import sys

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from anatomy_classes import NUM_CLASSES
from verify_hrnet_w32 import build_hrnet_w32, sha256
from ucsd_bmets_metseg import Case, resample_xyz
from retrain_v2_finetuned import load_volume_v2, SLICES, RADIUS

folder, checkpoint, destination = map(Path, sys.argv[1:])
paths = {name: folder / f"{name}.nii.gz" for name in ("T1", "T1c", "T2", "FLAIR")}
case = Case("validation", "anatomy", "validation", paths, {name:sha256(path) for name,path in paths.items()})
volume = load_volume_v2(case)
device=torch.device("cpu")
torch.set_num_threads(4)
model=build_hrnet_w32()
old=model.aux_head[3]
model.aux_head[3]=torch.nn.Conv2d(old.in_channels,NUM_CLASSES,old.kernel_size,stride=old.stride,
                                padding=old.padding,bias=old.bias is not None)
model.deep_supervision=False
with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
assert state["epoch"]==15
model.load_state_dict(state["state_dict"],strict=True)
model=model.eval().to(device)
with torch.inference_mode():
    images=torch.as_tensor(volume.images,device=device)
    depth,width,height=images.shape[1:]
    padded=F.pad(images,(0,-height%16,0,-width%16,RADIUS,RADIUS))
    windows=padded.unfold(1,SLICES,1).permute(1,0,4,2,3)
    working=np.empty((depth,width,height),dtype=np.uint8)
    for i in range(depth):
        if i % 20 == 0:
            print(f"Anatomy slice {i}/{depth}",flush=True)
        logits=model(windows[i:i+1].reshape(1,-1,*padded.shape[-2:]))
        if logits.shape[1]!=NUM_CLASSES or not torch.isfinite(logits).all():
            raise ValueError("invalid anatomy logits")
        working[i]=logits[0,:,:width,:height].argmax(0).byte().cpu().numpy()
native=resample_xyz(np.moveaxis(working,0,-1),volume.working_affine,
                    volume.reference.shape,volume.reference.affine,order=0)
header=volume.reference.header.copy()
header.set_data_dtype(np.uint8)
nib.save(nib.Nifti1Image(native.astype(np.uint8),volume.reference.affine,header),destination)
