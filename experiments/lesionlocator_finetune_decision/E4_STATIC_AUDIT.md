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
