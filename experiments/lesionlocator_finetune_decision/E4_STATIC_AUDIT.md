# E4 static evidence

The independent [CPU checkpoint audit](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46762523319) read and verified official fold 0 SHA-256 `f00f2e71392a88f922fcdfa852b71c9fdbdf9c14c33472a21c104398f2266596`. It identified the tracking constructor and `3d_fullres` configuration.

| Checkpoint namespace | Tensor keys | Bytes, excluding buffers recognized by static name |
|---|---:|---:|
| Registration | 188 | 282,723,664 |
| Conditional encoder, including paths under the decoder | 896 | 1,444,759,040 |
| Conditional decoder | 50 | 89,134,976 |
| Conditional segmentation heads | 10 | 6,440 |

These are bytes summed by stored key. Encoder aliases, buffers, unique parameter counts and head structure require strict reconciliation against constructed modules. Static key counts alone cannot size a training job.

The pinned [tracking constructor](https://github.com/MIC-DKFZ/LesionLocator/blob/ef073baaa0dcba8dd036ec5a29f130db18c9d580/lesionlocator/training/LesionLocatorTrainer/LesionLocatorTrainerTrack.py) builds the U-Net and Registration modules. The separately published [segmentation constructor](https://github.com/MIC-DKFZ/LesionLocator/blob/ef073baaa0dcba8dd036ec5a29f130db18c9d580/lesionlocator/training/LesionLocatorTrainer/LesionLocatorTrainerSegment.py) also exposes architecture construction. The official [non-inference forward path](https://github.com/MIC-DKFZ/LesionLocator/blob/ef073baaa0dcba8dd036ec5a29f130db18c9d580/lesionlocator/modules/tracknet.py#L160-L240) references `x1_mask` without accepting it as an argument. Longitudinal data loading, target construction, optimization and recovery would require a verified training implementation.

The official repository includes [GPL v3](https://github.com/MIC-DKFZ/LesionLocator/blob/ef073baaa0dcba8dd036ec5a29f130db18c9d580/LICENSE). The [published weight record](https://zenodo.org/records/15174217) lists CC BY-NC-SA 4.0 in its [API metadata](https://zenodo.org/api/records/15174217). The frozen UCSD-BMETS-Longitudinal v1 [collection](https://www.cancerimagingarchive.net/collection/ucsd-bmets-longitudinal/) lists CC BY 4.0 and its dataset citation and TCIA usage policy. Project output remains private at patient and checkpoint level. Confirm applicable attribution, noncommercial use and share-alike terms before any future distribution of modified official weights.

E4's scientific decision uses completed E0–E3 results.

## Strict independent load

The [CPU isolated U-Net load](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764919458) loaded all expected official keys with exact shapes and dtypes from the SHA-verified fold 0 checkpoint. It constructed only the U-Net, with the frozen 96 × 256 × 256 patch, and recorded zero stored U-Net buffers. The unique parameters total 102,350,634, independent of duplicated state-dictionary aliases.

| Module | Unique parameters | FP32 parameter bytes |
|---|---:|---:|
| Encoder | 90,297,440 | 361,189,760 |
| Decoder excluding heads | 12,051,584 | 48,206,336 |
| Segmentation heads | 1,610 | 6,440 |

With the complete U-Net resident, base FP32 parameter, gradient and AdamW state estimates are approximately 390.46 MiB for heads only, 528.37 MiB for decoder plus heads, or 1,561.75 MiB for complete U-Net updates. These estimates leave out activations, deep-supervision logits, runtime workspace and per-device parallel-runtime overhead. The inference model uses no deep supervision. These values are lower bounds on training memory.

## Independent Registration load

The [strict CPU Registration check](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46814056287) verified all Registration checkpoint keys, tensor shapes and dtypes with the official 175³ grid. It found **70,680,916 unique parameters** (282,723,664 bytes) and **411,446,232 runtime buffer bytes** across 70 registered buffers. The runtime buffer total includes non-persistent geometry buffers and is larger than the sum of named buffers stored in the checkpoint.

| FP32 scenario | Parameter, gradient, AdamW and known Registration buffer floor |
|---|---:|
| Registration trainable, U-Net absent | 1,470.89 MiB |
| Registration trainable, frozen U-Net resident | 1,861.33 MiB |
| Both modules trainable and resident | 3,032.64 MiB |

The 96 × 256 × 256 U-Net patch contains 6,291,456 voxels. One full-resolution FP32 activation channel occupies 24 MiB. One 175³ FP32 volumetric channel occupies approximately 20.44 MiB. The runtime can retain many channels, intermediate layers and gradient tensors. The floors above exclude those activations, deep-supervision tensors, deformation workspaces, casts and distributed communication buffers. Each DDP device carries its own copy of the model. These checks establish module separability and memory lower bounds. They leave the full training peak unmeasured.

## Future supervision inventory

The frozen Train inventory contains 3,671 Strict pairs of lesion instances from 193 patients and 443 adjacent examinations. The primary Extended rule adds 246 proxies from 56 patients. Strict includes 1,106 targets ≤10 mm³ and 1,892 <27 mm³. Extended-only adds 72 and 121 in those respective size cuts. Strict has 551 instances with target volume at least doubled and 1,254 at least halved. These figures establish a viable pool for conditional segmentation research, with close controls for patient-level splitting and proxy quality.

The pool for supervised Registration is less direct. Mask-pair correspondence supports regional evaluation, while reliable MRI deformation targets and safe labels for ambiguous, new or absent instances remain unverified. The 3,475 unresolved historical instances cannot serve as disappearance negatives by default. See the [frozen reference audit](E0_REFERENCE_AUDIT.md).
