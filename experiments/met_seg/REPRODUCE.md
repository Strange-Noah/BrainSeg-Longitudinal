# Reproducing the Met-Seg results

This guide takes a teammate from nothing to the validation results in [RESULTS.md](RESULTS.md), using the trained weights. Retraining from scratch is described in [README.md](README.md#reproducing) and needs about a day per model on an RTX 4090.

## What you need

| Item | Where |
|---|---|
| This branch of the team repository | `git clone --branch feat/kaile-metseg-hrnet25d https://github.com/Strange-Noah/BrainSeg-Longitudinal.git` |
| The private weights folder `metseg-hrnet25d-v3tri-kaile-20261205` | Ask Kaile for access. Download the whole folder; it includes `private/` and `reference/`. |
| UCSD-BMETS-Longitudinal v1 as released by TCIA | `<data>/UCSD-BMETS-Longitudinal/BMETSxxxx_yy/*.nii.gz` plus `<data>/metadata/*.tsv`. Every input file is checked against our SHA-256 list. |
| Protocol v1 `patients.csv` | Team private storage (SHA-256 `57f5af55…`) |
| Python 3.12 and git | — |
| A CUDA GPU with bfloat16 | RTX 30/40, A10, A100, L4 or H100. T4, V100 and P100 do not work. Without such a GPU, use the CPU route below, which is much slower. |

## Step 1: environment

Install PyTorch with the CUDA build for your machine from https://pytorch.org. Then install the other packages:

```sh
python -m pip install -r experiments/met_seg/requirements.txt -r research/requirements.txt
```

## Step 2: build the workspace

The scripts expect a fixed folder layout. One command builds it from the pieces above. It links large folders instead of copying them, checks the weights against `SHA256SUMS`, clones the upstream Met-Seg code at the pinned commit and applies our patch. At the end it loads the protocol v1 split as a check.

```sh
python experiments/met_seg/src/kit/setup_workspace.py --repo . --weights <weights folder> \
  --data <data> --split <patients.csv> --workspace <ws>
cd <ws>/tools/met_seg
```

Run every remaining command from `<ws>/tools/met_seg`.

## Step 3: quick check on a few visits (minutes)

Run the three members on the first N validation visits, then compare with our per-visit reference table.

- **GPU**: `kit/any_gpu.py` lets the scripts, which were written for an RTX 4090, run on any bf16 GPU.
- **CPU**: replace `python kit/any_gpu.py` with `python` and add `--cpu` to each `infer` command.

```sh
python kit/any_gpu.py ensemble_views.py infer --member v3ax --run ../../outputs/met_seg/v3_combined_070mm --epochs 4 6 --limit 2
python kit/any_gpu.py ensemble_views.py infer --member cor  --run ../../outputs/met_seg/v4_z070_s5_e8_anatomy_coronal --epochs 8 --limit 2
python kit/any_gpu.py ensemble_views.py infer --member sag  --run ../../outputs/met_seg/v4_z070_s5_e6_anatomy_sagittal --epochs 6 --limit 2
python kit/check_reproduction.py --v3 ensemble_v1/v3ax/visits:v3axens_tta4 \
  --reference ../../outputs/met_seg/reproduction/validation_fixed_config.csv
```

How to read the verdict:

- **`MATCH`**: every visit is within 0.001 Dice of ours.
- **`CLOSE`**: within 0.02. This is expected on CPU, because float32 differs slightly from the bf16 GPU runs.

## Step 4: full validation results (GPU, several hours)

Drop `--limit` to run all 159 validation visits. The axial member here comes from `tune_postprocess.py`, the same path as the reported numbers.

```sh
python kit/any_gpu.py tune_postprocess.py infer --v3-epochs 4 6 --no-v2
python kit/any_gpu.py ensemble_views.py infer --member cor --run ../../outputs/met_seg/v4_z070_s5_e8_anatomy_coronal --epochs 8
python kit/any_gpu.py ensemble_views.py infer --member sag --run ../../outputs/met_seg/v4_z070_s5_e6_anatomy_sagittal --epochs 6
python kit/check_reproduction.py --reference ../../outputs/met_seg/reproduction/validation_fixed_config.csv
python fusion_rules.py --members v3 cor sag --name v3_cor_sag_rules        # -> ensemble_v1/sweep_v3_cor_sag_rules
python stage_compare.py ../../outputs/met_seg/ensemble_v1/sweep_v3_cor_sag_rules --base v3
python ensemble_views.py export --name v3_cor_sag_rules --config v3+cor+sag:0.3:0.85:0   # --name = the sweep
```

What each final step reproduces:

| Command | Reproduces |
|---|---|
| `check_reproduction.py` | Patient-macro Dice 0.552 at the fixed configuration |
| `stage_compare.py` | The cross-tuned headline table in RESULTS.md (thresholds only, no minimum size) |
| `export` | The official evaluator row, with HD95, sensitivity and FP per scan |

## Tested

Run on 2026-12-05 on Windows with an RTX 4090. Two kinds of test were done.

**Clean-room rebuild.** The workspace was built in a new folder with `setup_workspace.py`, from three things only:

- a fresh `git clone` of this branch from GitHub;
- the weights folder, byte-identical to the private Drive copy;
- the TCIA release.

Step 3 was then run on the first 2 validation visits, with all three members started through `kit/any_gpu.py`.

| Check | Result |
|---|---|
| Each member at threshold 0.5 vs the masks its training run saved | 2/2 visits identical, voxel for voxel, for all three members |
| `check_reproduction.py` vs the reference table | **MATCH** on both visits: identical Dice and identical predicted-voxel counts, max per-visit difference 0 |

**Adapter.** `predict(sample)` was called on a follow-up validation visit, with the sample built exactly as `research.dataset.Dataset.load` builds it and `METSEG_PREVIOUS_ROOT` set.

| Check | Result |
|---|---|
| Output format | uint8, values {0, 1}, on the T1c reference grid |
| Mask vs the reported pipeline's mask | Identical: Dice 1.0000, 0 differing voxels |
| Run time | 4.0 min on the GPU at a 0.6 duty cycle |

**Not tested:**

- a GPU other than the RTX 4090; `any_gpu.py` was exercised on the 4090 only;
- Linux or macOS;
- the R2 data path of `research.dataset`;
- the full 159-visit run in step 4.

## Using Met-Seg in the team harness (`research.run_visit`)

`experiments/met_seg/predict.py` provides `predict(sample)`:

```sh
METSEG_WORKSPACE=<ws> METSEG_PREVIOUS_ROOT=<data>/UCSD-BMETS-Longitudinal python -m research.run_visit --manifest ... --cache ... --partition validation --index 0   --predictor experiments.met_seg.predict:predict --model-version metseg-v3tri-20261205   --metadata run-metadata.json --git-sha <sha> --output <out>
```

It runs the same pipeline as the reported fixed configuration and returns a binary mask on the T1c grid. Each of the three members runs in its own process.

The model also takes the T1c of the patient's previous visit as an input, but `run_visit` passes only the current visit. Set `METSEG_PREVIOUS_ROOT` to the raw release folder and the adapter reads that previous T1c, as the reported results did. It reads only that image, never labels. Without the variable, the previous-visit channel is zero, as for a first visit, and predictions on follow-up visits will differ somewhat from the reported ones.

**Status: verified** on a follow-up visit; the mask was identical to the reported pipeline's (see Tested). Each member honours an optional `<ws>/outputs/met_seg/gpu_duty.txt` duty cycle (for example `0.6`), which only adds sleeps.

## Known differences from the original machine

- **nibabel.** It was vendored in `tools/met_seg/.deps` on the training machine, so install it from `requirements.txt`.
- **Repository name.** The repository was renamed to BrainSeg-Longitudinal. The scripts still import it under its old folder name, `BrainTumour-CNNViT-Segmentation`, and `setup_workspace.py` creates that link.
- **FastSurfer labels.** They are used only to sample training negatives. The workspace gets an empty FastSurfer manifest, which does not change predictions.
- **Self-tests.** Exam IDs in the self-test code are redacted, so the `--self-test` options of the training scripts do not run in a shared checkout.
