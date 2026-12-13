# Novo Nordisk Longitudinal MRI Research

Research code for patient-level longitudinal brain-metastasis segmentation and tracking using UCSD-BMETS-Longitudinal. Segmentation is performed independently for each visit; longitudinal lesion identity is a downstream tracking task.

This is the consolidated project README. It combines setup, experiment commands, protocol rules, viewer setup, and the Swin UNETR results available so far. Detailed technical and governance records remain in the linked project documents.

## Project status

- **Frozen protocol:** 300 patients split into 210 train, 45 validation, and 45 test patients, stratified by visit count. A patient’s visits remain in one partition.
- **Primary target:** enhancing tissue (original UCSD label 3). Optional secondary target: tumor core (labels 1 and 3).
- **Inputs:** T1, T1c, T2, FLAIR in that order. Visits are modeled independently.
- **Current validation finding:** label-guided hard-negative training lowered raw false positives from 97.89 to 20.97 per scan versus local-crop p05, while sensitivity decreased from 0.4644 to 0.4281. The joint threshold/component sweep found no configuration with zero false positives on all 159 visits.
- **Operating-point finding:** hard-negative threshold 0.20 with a 0.25 mm³ component cutoff gave Dice 0.3024, sensitivity 0.4485, and 23.24 false positives per scan. This is a validation candidate only; no test results are available.
- **Test:** the test partition has not been used for model or threshold selection. Run it once after validation-based choices are frozen.

All scores below are patient-macro means on 45 validation patients and 159 visits. Visit metrics are averaged within patient first, then across patients. Higher Dice/sensitivity and lower HD95/FP/volume error are preferred.

## Repository layout

| Path | Purpose |
| --- | --- |
| research/ | Shared dataset loader, evaluator, geometry, and prediction handoff |
| experiments/ | Swin UNETR training/evaluation, CNN-ViT and nnU-Net adapters, analyses |
| protocol/v1/ | Frozen patient split, manifest metadata, task/evaluation protocol |
| cloud/ | R2 and TCIA helpers and verification workflows |
| deployment/longitudinal_viewer/ | Gradio viewer for 3D MRI and aligned mask |
| docs/longitudinal/ | Architecture, operations, governance, verification, and reports |
| outputs/ | Local checkpoints, predictions, and reports; keep large files untracked/private |

## Frozen experiment protocol

Split files: protocol/v1/patients.csv and protocol/v1/split.json.

Split SHA-256:

    57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0

Canonical visit manifest SHA-256 used for Swin:

    040ec6c523d5beae43a30b64fede2bee226e1a08e8c14b2cca8043b01b9c39f4

The cohort has 300 patients and 1,065 examinations. The complete-four-modality eligibility rule applies. T1c is reference geometry; the shared loader resamples nonmatching MRI grids as needed and preserves source labels. Model-native preprocessing is allowed if predictions are restored to original T1c geometry for evaluation/export.

### Targets and shared evaluation

- Enhancing tissue: raw label 3 only. Tumor core: raw labels 1 and 3.
- Components use 26-connectivity in the shared evaluator.
- Lesions are matched one-to-one by maximum-cardinality matching on any positive voxel overlap.
- HD95 is the maximum of both directed 95th-percentile surface distances in physical mm.
- Two empty masks yield Dice 1 and HD95 0. One empty mask yields Dice 0 and undefined HD95. Sensitivity is undefined when there are no truth lesions.
- False positives are unmatched predicted components per visit. Volume error uses determinant-derived mm³.
- Defined visit metrics are averaged per patient, then patient means are averaged; defined-patient counts are retained.
- The official evaluator does not filter by component size. Report filtered masks separately from raw model output.

Slicer Islands uses a different connected-neighbour rule than the shared evaluator. Use Slicer for visual review; use shared evaluator outputs for benchmark component counts and scores.

## Environment and data preparation

Swin runs used the bmets-swin Conda environment on Windows, an NVIDIA RTX 5060 Laptop GPU, PyTorch 2.15.0+cu132, and MONAI 1.6.1. Install the CUDA-enabled PyTorch build using the official [Windows/Pip/Python/CUDA selector](https://pytorch.org/get-started/locally/); the repository requirements do not pin PyTorch. Verify GPU visibility with the command below.

~~~powershell
conda activate bmets-swin
python -m pip install --upgrade pip
python -m pip install -r .\research\requirements.txt
python -m pip install monai einops
python -c "import torch, monai; print('torch',torch.__version__); print('CUDA',torch.cuda.is_available()); print('GPU',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected'); print('MONAI',monai.__version__)"
~~~

For R2-backed operations, use the approved local AWS profile or runtime secret store. Never put keys in the repository, command history, screenshots, or metadata. Keep cache outside Git; an external drive is fine.

~~~powershell
$project = "C:\Users\chany\Desktop\BlendEd\Novo Nordisk Project\bmets\bmets-project"
$cache = "E:\bmets-cache"  # Or choose another local/external-drive folder.
New-Item -ItemType Directory -Force $cache | Out-Null
Set-Location $project
python -m experiments.download_manifest --output "$cache\visits.jsonl"
~~~

The manifest command checks the frozen manifest digest. Test configured R2 loading and evaluator wiring with:

~~~powershell
python -m research.real_smoke
~~~

real_smoke checks data/evaluator wiring; its reference-mask identity metrics are not learned model results.

## Shared inference handoff

Model owners are CNN-ViT (Zihan/Kaile), Swin UNETR, and nnU-Net v2 (Qiu). Each adapter must accept image-only input and return a binary mask in original T1c geometry. Inference must not use the reference mask or target, create ground-truth-derived inference crops, or fit preprocessing on validation/test data. Model-specific transforms are allowed if predictions return to original T1c geometry.

Install research/requirements.txt plus the selected model framework in the owner’s environment. For a module exposing my_model.predict:predict:

~~~powershell
python -m research.run_visit `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictor my_model.predict:predict `
  --model-version MODEL-CHECKPOINT-SHA `
  --git-sha CODE-SHA `
  --metadata "$project\run-metadata.json" `
  --partition validation `
  --output "$project\outputs\unique-run"
~~~

Private metadata contains checkpoint_ref, framework_version, and model_config. Keep credentials out. The reference-mask smoke predictor is a wiring check, not a learned model. Adapters receive a 4×X×Y×Z image tensor. CNN–ViT uses CNN_VIT_SCRIPT for its TorchScript export; Swin uses SWIN_CHECKPOINT, SWIN_FEATURE_SIZE, and SWIN_ROI_SIZE; nnU-Net uses NNUNET_DATASET_ID, NNUNET_CONFIG, and NNUNET_FOLD plus its normal framework paths. Do not interpret nnU-Net internal cross-validation folds as the frozen project split.

## Swin UNETR workflow and commands

The trainer uses MONAI 3D Swin UNETR, four inputs, two output classes, batch size one, 96³ ROI, feature size 24, CUDA mixed precision, gradient checkpointing, and AdamW (lr 1e-4, weight decay 1e-5). Each modality is z-scored over nonzero voxels. File loading, NIfTI decompression, normalization, connected-component labeling, and crop construction are CPU work; forward/backward and optimizer updates are GPU work. GPU utilization can be intermittent.

Runs were randomly initialized, without pretrained Swin weights. A full epoch used 746 optimizer updates. The trainer supports patient/lesion sampling, local crops, support-mask options, alternative losses, patient-balanced checkpoint selection, and epoch-boundary resume.

The trainer also supports label-guided hard-negative crops. With `--hard-negative-fraction 0.5`, half of the existing 25% negative crops are centered on original labels 1, 2, or 4 (about 12.5% of all crops). This changes crop selection only; labels and targets are unchanged. It is not prediction-mined hard-negative training.

### One-epoch GPU sanity run

Use a fresh output path. This checks the pipeline with four train visits and two validation visits; it is not a reportable baseline.

~~~powershell
python -m experiments.train_swin_unetr `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --output "$project\outputs\swin_unetr_bmets\sanity_new" `
  --epochs 1 --max-train-visits 4 --max-val-visits 2
~~~

If memory is insufficient, try --roi 64 in a new folder. The trainer will not overwrite an existing run folder.

### Full training

The listed full runs used 21 epochs, ROI 96, feature size 24, seed 42, baseline loss, and no support mask, unless noted. The original Swin baseline selected on 12 validation patients; later runs used one fixed visit from each of 45 validation patients.

Sampling-only lesion-uniform template:

~~~powershell
$run = "$project\outputs\swin_unetr_bmets\lesion_uniform_v1_reproduction"
python -m experiments.train_swin_unetr `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --output "$run" `
  --epochs 21 --roi 96 --feature-size 24 `
  --max-val-visits 45 --seed 42 `
  --sampling lesion_uniform `
  --local-crop-probability 0 --local-crop-scale 0.75 `
  --loss baseline --support-mask none
~~~

For inverse-volume lesion selection, use --sampling lesion_balanced. lesion_uniform selects available connected lesions uniformly. Both use patient-balanced draws, rotate through visits, sample lesion components without replacement until used, and use 25% negative crops.

Local-crop p05 uses the same settings with a 50% probability and 0.75 scale:

~~~powershell
$run = "$project\outputs\swin_unetr_bmets\lesion_uniform_multiscale_p05_new"
python -m experiments.train_swin_unetr `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --output "$run" `
  --epochs 21 --roi 96 --feature-size 24 `
  --max-val-visits 45 --seed 42 `
  --sampling lesion_uniform `
  --local-crop-probability 0.5 --local-crop-scale 0.75 `
  --loss baseline --support-mask none
~~~

Voxel controls use --sampling voxel or --sampling voxel_patient_balanced. Current supported modes are voxel, voxel_patient_balanced, lesion_balanced, and lesion_uniform; confirm with python -m experiments.train_swin_unetr --help if code changed.

The completed hard-negative run used the same 21-epoch lesion-uniform p05 settings with `--hard-negative-fraction 0.5`:

~~~powershell
$run = "$project\outputs\swin_unetr_bmets\lesion_uniform_hardneg_label124_v1"
python -m experiments.train_swin_unetr `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --output "$run" `
  --epochs 21 --roi 96 --feature-size 24 `
  --max-val-visits 45 --seed 42 `
  --sampling lesion_uniform `
  --local-crop-probability 0.5 --local-crop-scale 0.75 `
  --loss baseline --support-mask none `
  --hard-negative-fraction 0.5
~~~

At 96³, half of lesion-centered p05 draws start from a 0.75-scale crop resized to the same network ROI. The crop can expand to retain the selected lesion plus margin. This increases lesion scale while reducing surrounding context.

### Resume

Resume from last_training_state.pt produced by the resumable trainer. Keep the same output folder and settings; --epochs is the total target epoch count.

~~~powershell
$run = "$project\outputs\swin_unetr_bmets\lesion_uniform_multiscale_p05"
python -m experiments.train_swin_unetr `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --output "$run" `
  --resume "$run\last_training_state.pt" `
  --epochs 21 --roi 96 --feature-size 24 --max-val-visits 45 --seed 42 `
  --sampling lesion_uniform `
  --local-crop-probability 0.5 --local-crop-scale 0.75 `
  --loss baseline --support-mask none
~~~

--init-checkpoint warm-starts weights but resets optimizer/epoch state; it is not an exact resume. A failure mid-epoch repeats that epoch.

### Full validation and test

Use checkpoint and metadata from the same run. Choose a new output directory.

~~~powershell
$checkpoint = "$run\best_checkpoint.pt"
$metadata = "$run\run_metadata.json"
$codeSha = (git rev-parse HEAD).Trim()
$validationOutput = "$run\validation_full"
python -m experiments.run_swin_partition `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --checkpoint "$checkpoint" `
  --metadata "$metadata" `
  --partition validation `
  --model-version "swinunetr-experiment-name" `
  --git-sha $codeSha `
  --output $validationOutput
~~~

After freezing checkpoint and settings from validation, evaluate test once into a new folder:

~~~powershell
python -m experiments.run_swin_partition `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --checkpoint "$checkpoint" `
  --metadata "$metadata" `
  --partition test `
  --model-version "swinunetr-experiment-name" `
  --git-sha $codeSha `
  --output "$run\test_final"
~~~

Visit outputs include original-T1c-grid seg.nii.gz, prediction.json candidate metadata, and (in the Swin runner) prob_enhancing.nii.gz.

## Threshold and component-size analyses

### Probability threshold sweep

This reads saved probability maps; it does not retrain.

~~~powershell
$validationOutput = "$project\outputs\swin_unetr_bmets\lesion_uniform_multiscale_p05\validation_full"
python -m experiments.sweep_swin_thresholds `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictions "$validationOutput" `
  --output "$validationOutput\threshold_sweep.json" `
  --fp-limit 47
~~~

The sweep tests 0.20–0.80 in 0.05 steps. No tested threshold met the 47 false-positive-per-scan limit.

### Minimum connected-component volume

This is post-processing, not retraining. It starts from probability >0.5, labels components using the shared 26-connected rule, and removes components smaller than each physical-volume cutoff. Raw masks remain unchanged.

~~~powershell
$sweep = "$project\outputs\swin_unetr_bmets\lesion_uniform_multiscale_p05\component_size_sweep_v1"
python -m experiments.sweep_swin_component_sizes `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictions "$validationOutput" `
  --output $sweep `
  --minimum-mm3 "0,0.25,0.5,1,2,5,10,27"
~~~

Review component_size_sweep.json and each variant’s metrics.json. Zero is the unfiltered control. A component is retained if its volume is at least the cutoff. Check lesion-size sensitivity before selecting a cutoff.

### Lesion sensitivity by reference volume

Use the same volume-bin edges for every comparison. Example:

~~~powershell
$variant = "$sweep\min_0p25mm3"
python -m experiments.analyze_swin_lesion_sizes `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictions "$variant" `
  --partition validation `
  --bins-mm3 27,200 `
  --output "$variant\lesion_size_metrics.json"
~~~

This supplementary report leaves shared metrics unchanged. It uses 26-connected components and one-to-one any-overlap matching.

## Full-validation Swin UNETR results

All rows use 45 patients and 159 visits. The initial baseline selected from 12 validation patients; later runs used the 45-patient fixed selector. Comparisons are descriptive where settings, selection policies, or source revisions differ.

| Run | Sampling or change | Best epoch | Dice | HD95 (mm) | Sensitivity | FP/scan | Abs. volume error (mm³) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial baseline run_f24_roi96 | Original voxel sampler; 12-patient selector | 21 | 0.2552 | 74.03 | 0.4808 | 56.10 | 2,503.68 |
| voxel_selector45_control | Voxel sampler; 45-patient selector | 19 | 0.2745 | 75.72 | 0.4509 | 59.96 | 1,596.04 |
| voxel_patient_balanced_v1 | Patient-balanced voxel sampler | 20 | 0.2638 | 79.34 | 0.4459 | 75.94 | 1,576.25 |
| lesion_balanced_v1 | Lesion-centered, inverse-volume-weighted choice | 16 | 0.2853 | 103.37 | 0.4928 | 144.61 | 1,700.76 |
| lesion_uniform_v1 | Lesion-centered, uniform choice | 18 | 0.2918 | 75.07 | 0.4423 | 46.96 | 1,514.75 |
| lesion_uniform_multiscale_p05 | Lesion-uniform plus local crop on 50% of draws | 21 | 0.2948 | 77.35 | 0.4644 | 97.89 | 1,494.06 |
| lesion_uniform_hardneg_label124_v1 | p05 plus label-guided hard negatives (50% of negative crops) | 21 | 0.2967 | 69.77 | 0.4281 | 20.97 | 1,361.93 |

### Interpretation

- lesion_balanced_v1 had highest sensitivity but also the most false positives and highest HD95: a mixed outcome.
- lesion_uniform_v1 had the fewest false positives and lowest volume error in this set, with the second-highest Dice.
- Local crops modestly raised Dice/sensitivity and slightly reduced volume error versus lesion-uniform v1, while false positives rose from 46.96 to 97.89 per scan and HD95 worsened 2.28 mm. Local crops are not a clear overall improvement.
- Compared with local-crop p05, hard-negative training reduced false positives by about 78.6%, improved HD95 by 7.58 mm and reduced absolute volume error by about 132 mm³. Dice increased slightly (0.0019), while lesion sensitivity decreased by 3.63 percentage points. This is a substantial false-positive improvement with a measurable recall cost.
- The first baseline used a 12-patient selector; later runs used 45. Full-partition results share a cohort, but checkpoint selection differs.
- The local-crop training log ended at epoch 21 with mean loss 0.5987 and selector Dice 0.3566 on the fixed 45-patient, one-visit-per-patient selector. That selector score is separate from the 159-visit patient-macro Dice of 0.2948.
- Some run metadata records a dirty working tree. Keep source SHA and experiment-code hash with each run; comparisons are not perfectly source-frozen.

### Probability threshold results for local-crop p05

| Cutoff | Dice | Sensitivity | FP/scan | HD95 (mm) | Abs. volume error (mm³) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.2936 | 0.4766 | 112.86 | 77.59 | 1,567.40 |
| 0.50 | 0.2948 | 0.4644 | 97.89 | 77.35 | 1,494.06 |
| 0.80 | 0.2941 | 0.4481 | 84.79 | 77.56 | 1,451.74 |

*Rounded to two decimals. No tested probability cutoff reached 47 false positives per scan. Increasing the cutoff alone did not sufficiently control false positives.

### 3D Slicer review

Three representative local-crop p05 cases were loaded with T1c, label-3 reference, prediction, and probability map. Prediction clones were split into islands and component statistics were exported.

| Visit | Slicer islands | One-voxel islands | Islands <27 mm³ | Evaluator context |
| --- | ---: | ---: | ---: | --- |
| BMETS0088_04 | 245 | 213 (87%) | 240 (98%) | Empty reference; 240 false positives |
| BMETS0243_01 | 266 | 205 (77%) | 249 (94%) | 9/69 lesions matched; 253 false positives |
| BMETS0281_01 | 270 | 221 (82%) | 254 (94%) | 2/3 lesions matched; 259 false positives |

These examples show many tiny predicted islands but cannot describe all validation visits. Slicer and the evaluator use different connectivity conventions. Use shared evaluator metrics for benchmark results. Classify visual candidates as isolated specks, coherent structures, fragments, or possible alignment/label issues.

### Component-size sweep across all validation visits

Input masks used probability >0.5. Metrics are patient-macro except lesion fractions, which are pooled over lesions.

| Min volume (mm³) | Dice | Sensitivity | FP/scan | HD95 (mm) | Small lesions matched (<27 mm³) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0, unfiltered | 0.2948 | 0.4644 | 97.89 | 77.35 | 67/736 (9.1%) |
| 0.25 | 0.2962 | 0.4591 | 29.33 | 74.69 | 62/736 (8.4%) |
| 0.5 | 0.2966 | 0.4484 | 22.47 | 73.88 | 60/736 (8.2%) |
| 1 | 0.2969 | 0.4470 | 18.91 | 74.09 | 57/736 (7.7%) |
| 2 | 0.2975 | 0.4377 | 15.43 | 73.76 | 55/736 (7.5%) |
| 5 | 0.2996 | 0.4318 | 10.95 | 73.51 | 39/736 (5.3%) |
| 10 | 0.3017 | 0.4065 | 7.48 | 72.50 | 24/736 (3.3%) |
| 27 | 0.3268 | 0.3635 | 3.57 | 68.52 | 9/736 (1.2%) |

The validation set had 320 lesions from 27–200 mm³ and 182 at least 200 mm³. At 0.25 mm³, 154/320 medium lesions (48.1%) and 161/182 large lesions (88.5%) matched; unfiltered counts were 157/320 and 161/182. At 27 mm³, counts fell to 107/320 medium and 154/182 large, as well as 9/736 small.

**Interpretation:** 0.25 mm³ is a promising validation candidate: false positives fell about 70%, overall patient-macro sensitivity changed from 0.4644 to 0.4591, and five small plus three medium matched lesions were lost. The 27 mm³ cutoff had the best Dice and lowest false-positive rate but removed nearly all small-lesion matches. Do not choose a cutoff based on Dice alone. Review patient-level changes, agree on a sensitivity/false-positive rule, then lock one setting on validation and apply it once to test. Keep raw and filtered predictions separate.

### Hard-negative threshold and component-size results

The 21-epoch hard-negative run was evaluated on all 159 validation visits. The probability sweep tested 0.20 through 0.80 in 0.05 steps. The component sweep tested minimum volumes at probability >0.50. Both reports use patient-macro metrics. “Zero-FP visits” counts visits with no unmatched predicted components; it is not the patient-macro FP value.

Training completed 21 epochs with 746 updates per epoch. The final training loss was 0.5913 and the fixed 45-patient selector Dice was 0.3192; this selector score is separate from the full 159-visit patient-macro Dice of 0.2967.

| Probability threshold | Dice | Sensitivity | FP/scan | HD95 (mm) | Zero-FP visits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.3022 | 0.4500 | 31.13 | 71.41 | 10/159 |
| 0.25 | 0.3010 | 0.4430 | 28.69 | 71.09 | 10/159 |
| 0.50, raw | 0.2967 | 0.4281 | 20.97 | 69.77 | 13/159 |
| 0.80 | 0.2888 | 0.4229 | 15.82 | 68.27 | 15/159 |

| Minimum component volume at probability >0.50 (mm³) | Dice | Sensitivity | FP/scan | HD95 (mm) | Zero-FP visits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0, raw | 0.2967 | 0.4281 | 20.97 | 69.77 | 13/159 |
| 0.25 | 0.2968 | 0.4272 | 17.64 | 69.83 | 13/159 |
| 0.5 | 0.2969 | 0.4262 | 15.60 | 69.71 | 13/159 |
| 1 | 0.2972 | 0.4201 | 13.46 | 69.90 | 13/159 |
| 2 | 0.2977 | 0.4132 | 10.81 | 69.31 | 15/159 |
| 5 | 0.2994 | 0.3977 | 7.09 | 68.96 | 18/159 |
| 10 | 0.2999 | 0.3665 | 4.48 | 69.12 | 20/159 |
| 27 | 0.3452 | 0.3294 | 1.95 | 61.25 | 48/159 |

The joint evaluator in `experiments/sweep_swin_joint_threshold_components.py` tested all 104 combinations (13 thresholds × 8 component cutoffs). It computes Dice, lesion sensitivity, false positives, and volume error for the full grid, then calculates HD95 for selected candidates only.

| Threshold | Minimum volume (mm³) | Dice | Sensitivity | FP/scan | HD95 (mm) | Zero-FP visits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0 | 0.3022 | 0.4500 | 31.13 | 71.41 | 10/159 |
| 0.20 | 0.25 | 0.3024 | 0.4485 | 23.24 | 71.27 | 10/159 |
| 0.40 | 27 | 0.3474 | 0.3304 | 2.16 | Not computed | 44/159 |

The threshold 0.20 / minimum 0.25 mm³ setting was the highest-sensitivity point under the configured patient-macro FP limit of 29.34; sensitivity was 0.4485. No grid point met both FP/scan ≤29.34 and sensitivity ≥0.45. No grid point produced zero false-positive components across all validation visits. The highest-Dice point shown above has substantially lower lesion sensitivity, and its HD95 was not computed in this run.

The hard-negative threshold and component-only sweeps used the same prediction folder and validation manifest:

~~~powershell
$hardRun = "$project\outputs\swin_unetr_bmets\lesion_uniform_hardneg_label124_v1"
$hardValidation = "$hardRun\validation_full"
$analysis = "$hardRun\validation_analysis_v1"
python -m experiments.sweep_swin_thresholds `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictions "$hardValidation" `
  --output "$analysis\threshold_sweep.json" `
  --fp-limit 29.34

python -m experiments.sweep_swin_component_sizes `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictions "$hardValidation" `
  --output "$analysis\component_size_sweep" `
  --minimum-mm3 "0,0.25,0.5,1,2,5,10,27"
~~~

The joint sweep used the same run and validation settings:

~~~powershell
$hardRun = "$project\outputs\swin_unetr_bmets\lesion_uniform_hardneg_label124_v1"
$hardValidation = "$hardRun\validation_full"
$analysis = "$hardRun\validation_analysis_v1"
python -m experiments.sweep_swin_joint_threshold_components `
  --manifest "$cache\visits.jsonl" `
  --cache "$cache" `
  --predictions "$hardValidation" `
  --output "$analysis\joint_threshold_components_v1.json" `
  --fp-limit 29.34 `
  --sensitivity-floor 0.45
~~~

The script refuses to overwrite an existing output file. Use a fresh output name if reproducing the sweep.

The probability and component-only results are in `outputs/swin_unetr_bmets/lesion_uniform_hardneg_label124_v1/validation_analysis_v1/threshold_sweep.json` and `.../component_size_sweep/component_size_sweep.json`. The joint report is `.../joint_threshold_components_v1.json`.

## Recommended next steps

1. **Review the joint candidates.** Inspect lesions missed and remaining FP components for threshold 0.20 / cutoff 0.25 mm³, and compare them with the local-crop p05 0.25 mm³ operating point. Keep raw predictions for reference.
2. **Decide whether the validation target is acceptable.** The tested grid did not find a setting with zero FPs on all visits or one meeting both sensitivity ≥0.45 and FP/scan ≤29.34. Report the sensitivity/FP trade-off rather than describing any setting as zero-FP.
3. **If further training is needed, use verified training-set negatives.** Compare a small, predeclared range of `--hard-negative-fraction` values while holding architecture, seed, sampling, local-crop settings, loss, epoch budget, and validation selector constant. Use only training-patient data to build training negatives; do not mine validation/test predictions as training examples.
4. **Keep lesion-size sensitivity visible.** Report the number of true lesions matched in small, medium, and large volume bins for every candidate, alongside Dice, HD95, FP/scan, and volume error.
5. **Freeze one validation-selected configuration, then evaluate test once.** Record checkpoint, threshold, component rule, split hash, source SHA, and metrics. Do not adjust settings based on test results.
6. **Prepare the tracking handoff.** Export the selected prediction candidates in original T1c geometry and retain visit-level component volumes and world-coordinate centroids.

## Viewer setup and deployment notes

The local viewer displays orthogonal slices from a 3D MRI and optional aligned mask. It is for research review and synthetic demonstration, not diagnosis. Intended Hugging Face configuration uses Gradio 6.1.0 and Python 3.12.

~~~powershell
python -m pip install gradio==6.1.0 -r .\deployment\longitudinal_viewer\requirements.txt
python .\deployment\longitudinal_viewer\app.py
~~~

When packaging the viewer as a standalone Hugging Face Space, put this YAML front matter at the **Space repository root README**:

~~~yaml
---
title: Longitudinal MRI Viewer
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.1.0
python_version: '3.12'
app_file: app.py
---
~~~

A private Hugging Face Space was not created because the account plan returned HTTP 402. The viewer passed local checks with synthetic data; hosted deployment has not been tested. The existing TLOMMP Space was left in place. Details are in docs/longitudinal/verification.md and docs/longitudinal/handoff.md.

## Collaboration and governance

- Work on feature branches and use pull requests. Do not force-push or rewrite history.
- Keep raw images, clinical tables, per-patient outputs, checkpoints, and credentials in approved private storage. Commit code, schemas, hashes, and aggregate evidence only.
- Record experiment ID, manifest/split hashes, source SHA, environment, configuration, checkpoint provenance, and output hashes.
- Use separate scoped R2 credentials for read and output buckets in approved secret stores.
- Do not launch paid compute or full training without authorization.
- Preserve summer-archive and the historical TLOMMP Space.

## Further documentation

- AGENTS.md — project working rules
- protocol/v1/split.json and protocol/v1/patients.csv — frozen split
- experiments/SWINUNETR_BMETS.md — detailed Swin commands and original baseline
- experiments/SWIN_UNETR_BMETS_BASELINE_REPORT.md — original baseline analysis
- experiments/sweep_swin_joint_threshold_components.py — joint validation sweep implementation
- docs/longitudinal/swinunetr-new-code-implementation.md — sampling, losses, cache, resume, implementation
- docs/longitudinal/active-experiments.md — work log
- docs/longitudinal/handoff.md and docs/longitudinal/verification.md — storage, deployment, recovery
- docs/longitudinal/promotion.md — acceptance plan
