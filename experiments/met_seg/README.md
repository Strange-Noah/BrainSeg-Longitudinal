# Met-Seg HRNet-W32 2.5D tri-view (enhancing tissue)

Owner: Kaile (CNN workstream). Task: binary enhancing tissue, raw label 3. This folder shares the model code, architecture, hyperparameters, provenance hashes and the private location of the trained weights. It is a development snapshot of a model trained on a local RTX 4090, outside the shared `research.run_visit` adapter path.

Aggregate validation results are in [RESULTS.md](RESULTS.md). The test partition has not been used.

## Data and split

| Item | Value |
|---|---|
| Dataset | UCSD-BMETS-Longitudinal v1 (TCIA DOI 10.7937/5ejb-9g94), canonical manifest `040ec6c5…39f4` |
| Split | Team protocol v1, `57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0` |
| Train | 210 patients, 746 visits |
| Validation | 45 patients, 159 visits. Used for post-processing thresholds and model choice. |
| Test | 45 patients. Not used yet; it will be evaluated once at the end. |
| Team code used in training | `b7fd309102b338185d477f979f2b18753f3bd48f` (`research.evaluate`, `research.geometry`) |

## Architecture

### Backbone

The backbone is Met-Seg HRNetV2-W32 2D from [JonOttesen/Met-Seg](https://github.com/JonOttesen/Met-Seg) at commit `59e9fad69a8a250c682b0dcb8d390714fb7982a1`. Settings: SiLU, batch norm, attention disabled, no deep supervision.

- The upstream code has no licence file, so it is **not copied here**. Clone it at that commit and apply `src/hrnet2d_runtime.patch`. The patch removes an unused import and replaces `np.int` with `int`.
- The upstream 2D weights are documented in `src/checkpoints/download.json` (SHA-256 `b88691d4…7508`). `src/verify_hrnet_w32.py` checks the patched model against them.

Upstream references:

| Item | Link |
|---|---|
| Repository | https://github.com/JonOttesen/Met-Seg |
| 2D model and training definition | https://github.com/JonOttesen/Met-Seg/blob/main/hrnet2D.py |
| Pretrained 2D checkpoint (`2d_model.pth`) | https://drive.google.com/file/d/1G9D11GNS7m5zpNMDaC5CXzMrLr4XqP_q/view |
| Upstream conda environment | https://github.com/JonOttesen/Met-Seg/blob/main/environment.yml |

The links point to upstream `main`. The pinned commit above is the version used here. Our runtime environment is listed under Reproducing; it differs from the upstream `environment.yml`.

### 2.5D input (40 channels)

Each input is a stack of 5 neighbouring slices (offsets −2…+2) × 8 channels:

| Channel | Content |
|---|---|
| T2, T1c, T1, FLAIR | Model slot order, mapped from team order T1, T1c, T2, FLAIR. Per-visit, per-modality z-score over nonzero voxels. |
| TUBE, BLOB | Hessian vesselness and blob prior (`hessian_prior.py`). σ = 0.7, 1.4, 2.8 mm; max over scales; × 3; zero outside the brain. |
| PRIOR_T1c | T1c of the immediately preceding visit of the same patient. Zeros for the first visit. |
| PRIOR_ET | Previous label-3 annotation. In training it is dropped with p = 0.5, and the whole prior with p = 0.1. **Not used at validation or inference**: the channel is zero. |

The stem kernels for the 20 extra channels start at zero. The binary head is the upstream head.

### Initialisation: anatomy pretraining

Before the metastasis task, the network is pretrained on normal anatomy (`pretrain_anatomy.py`, config `configs/anatomy_pretrain.run_config.json`):

- Labels: FastSurfer v2.6.1 DKT+aseg pseudo-labels, mapped to 25 classes (`anatomy_classes.py`).
- Data: 199 training visits, plus 10 held-out visits.
- Training: 15 epochs, CE + batch soft Dice, 32 patches per visit, batch 8, AdamW.
- Learning rates: backbone 1e-4, stem 2e-4, new classifier 1e-3.

All three stage-1 members start from its epoch 15.

### Stage 1: three view members

| Member | Script | Working grid (mm) | Epochs | Weights used |
|---|---|---|---|---|
| Axial (V3) | `retrain_v3_combined.py` | 0.7 × 0.7 × 1.0 | 6 | mean logit of epochs 4 and 6 |
| Coronal (V4 view) | `retrain_view.py --view coronal` | 0.7 isotropic | 8 | epoch 8 |
| Sagittal (V4 view) | `retrain_view.py --view sagittal` | 0.7 isotropic | 6 | epoch 6 |

The coronal and sagittal members use the V4 recipe (`retrain_v4.py`). It builds the volume on the axial working grid and transposes it so the 2.5D window slides along the view's slice axis. The V4 recipe also adds one extra repeat per epoch of 29 training scans with extra-axial lesions; the rule is applied to training labels only.

Training is shared by all members. The exact values are in `configs/*.run_config.json`.

| Setting | Value |
|---|---|
| Crop | 224 × 224 |
| Patches | 32 per visit |
| Batch | 8 |
| Seed | 42 |
| Loss | Symmetric batch Dice (smooth 1) + BCE, 1:1 |
| Sampler | 50% instance-balanced lesion centres. The other 50% is split 3/8 V2 hard negatives, 3/8 vessel/dural hard negatives (≥ 3 mm from lesions), and 1/4 random brain. |
| Optimiser | AdamW, weight decay 2e-4 |
| Learning rate | Stem and head 2e-4, backbone 5e-5. 0.5-epoch warmup, then cosine decay to 2%. |
| Gradient clip | L2 5 |
| Batch norm | Running statistics frozen |
| Precision | bf16 autocast; FP32 loss and optimiser |
| Augmentation | 90° rotations, H/V flips, per-modality intensity scale [0.9, 1.1], Gaussian noise 0.05. Intensity augmentation is applied to the MR channels only. |

### Inference, fusion and post-processing

Code: `ensemble_views.py`, `tune_postprocess.py`, `fusion_rules.py`.

1. **TTA.** Each member runs 4-way flip TTA on its own grid. Its logits are transposed back to the axial grid and mapped to the native T1c grid by nearest neighbour, the same mapping the exporter uses.
2. **Fusion.** The fused probability is the arithmetic mean of the three members' probabilities. Each member stores only p ≥ floor (axial 0.2, coronal and sagittal 0.01), and missing values count as floor/2. The fused map is stored with floor 0.2.
3. **Post-processing.** Connected components (`research.evaluate.STRUCTURE`) at a low threshold are kept if their peak probability ≥ a high threshold. A minimum size can also be applied. The thresholds are chosen on the validation partition by repeated patient-level 2-fold cross-tuning: tune on one half of the patients, score the other half. Headline numbers use minimum size 0.

### Stage 2: 3D refiner (in progress, no weights yet)

Code: `src/stage2/`.

- **Purpose.** A second network re-examines each stage-1 candidate and decides whether to keep it, and refines its boundary.
- **Candidates.** Connected components of the fused probability at p ≥ 0.3.
- **Input.** A 64³ patch at 0.75 mm isotropic with 7 channels: T1, T1c, T2, FLAIR (z-scored over the brain), fused probability, candidate mask, and distance to the brain surface.
- **Network.** 3D residual U-Net, widths 32/64/128/256, 10.4 M parameters (`stage2/model.py`). It has a segmentation head and a keep/reject classification head.
- **Training data** (`stage2/extract.py`, `stage2/train.py`). Stage-1 TTA predictions on the training visits, mixed 25% ground-truth lesions, 25% true candidates and 50% false candidates. The probability channel gets dropout and noise so the refiner does not just copy it.
- **Model selection.** On a patient-grouped fold of the training set (fold 0 of nnU-Net's `splits_final.json`, seed 2026), not on validation.
- **Run order.** `stage2/chain_stage2.ps1`.

## Reproducing

The scripts expect this local workspace layout, with paths resolved relative to the script:

```text
<workspace>/BrainTumour-CNNViT-Segmentation/   this repository (research/ is imported)
<workspace>/tools/met_seg/                     contents of src/ (this folder)
<workspace>/tools/met_seg/upstream/            Met-Seg clone at 59e9fad + hrnet2d_runtime.patch
<workspace>/tools/met_seg/checkpoints/2d_model.pth
<workspace>/data/UCSD-BMETS-Longitudinal/full_download/   private imaging copy
<workspace>/data/team_protocol/protocol_v1_patients.csv   protocol v1 split (private)
<workspace>/outputs/met_seg/                   run outputs
```

Run order (Windows, Python 3.12):

```text
python pretrain_anatomy.py                                   # -> outputs/met_seg/anatomy_pretrain_v1
python retrain_v3_combined.py --anatomy-checkpoint <workspace>/outputs/met_seg/anatomy_pretrain_v1/epoch_15.pth
python retrain_view.py --view coronal  --z 0.7 --epochs 8 --eval-epochs 4 8
python retrain_view.py --view sagittal --z 0.7 --epochs 6 --eval-epochs 6
python tune_postprocess.py infer --v3-epochs 4 6        # V3 axial TTA4 logits + epoch ensemble (postprocess_v1)
python ensemble_views.py infer --member cor --run <coronal run> --epochs 8
python ensemble_views.py infer --member sag --run <sagittal run> --epochs 6
python ensemble_views.py sweep --members v3 cor sag
```

`gpu_serial.py` and `run_low_priority.py` are optional wrappers for a shared desktop GPU. `gpu_throttle.py` only adds sleeps and does not change the computation.

Environment used:

- Python 3.12.14, PyTorch 2.11.0+cu128, CUDA 12.8
- nibabel 5.5.0, NumPy 2.5.2, SciPy 1.18.1, scikit-learn 1.9.1
- NVIDIA RTX 4090

## Weights

The weights are not in GitHub. They are in a private Google Drive folder owned by Kaile, `metseg-hrnet25d-v3tri-kaile-20261205`. Ask Kaile for access; the link is not published here.

The folder holds:

- the four stage-1 checkpoints;
- the anatomy-pretraining initialisation;
- `SHA256SUMS` and a short `README.txt`.

`weights_manifest.json` lists every file with its byte size and SHA-256. Each file is a PyTorch dict with `state_dict`, `epoch`, `config_sha256` and the label or class metadata. Load it with `torch.load(path, map_location="cpu", weights_only=False)`.

Check the files after download with `sha256sum -c SHA256SUMS`, or `certutil -hashfile <file> SHA256` on Windows.

The weights are not in the R2 outputs bucket yet, because write access is not set up.

## Provenance and redactions

`SOURCE_SHA256.txt` lists two SHA-256 values for every shared file:

- **Training-time hash.** The same value appears in `code_sha256` of the run configs.
- **Hash of the copy here.**

They differ only where exam IDs were redacted. All redactions for the public repository:

- Literal exam IDs in self-test code and comments were replaced by `<train-exam-N>`. The mapping is kept privately.
- Exam-ID lists in the run configs were replaced by their count and SHA-256, and absolute local paths by `<workspace>/`.

Nothing else was changed.

## Reproduction and team adapter

- [REPRODUCE.md](REPRODUCE.md) explains how to rebuild the workspace from this branch, the private weights folder and the data, and how to check the results. The kit is in `src/kit/`.
- `predict.py` is the `predict(sample)` entry point for `research.run_visit`.

Both were verified on 2026-12-05 on an RTX 4090: a clean-room rebuild matched the reference table exactly, and the adapter's mask on a follow-up visit was identical to the reported pipeline's. Details are in REPRODUCE.md, under Tested.

## Not yet done

- The full 159-visit reproduction run and a test on a GPU other than the RTX 4090.
- Stage-2 refiner results and weights.
- The final retrain on all training visits and the single test evaluation.
