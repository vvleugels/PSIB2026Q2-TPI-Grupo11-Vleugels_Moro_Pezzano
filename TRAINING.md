# Tumor segmentation trained from scratch

The experimental 2.5D U-Net predicts a replacement tumor mask inside the supplied liver mask. It may remove baseline false positives. Every weight starts randomly; no online checkpoints, pretrained encoders, or external training images are used. PyTorch is the numerical training library, not a pretrained model.

## Target and evaluation rules

The target is **mean per-patient, full-volume Dice >=0.65** on patients absent from training and model selection. A validation score used to select the checkpoint or threshold is a development result, not proof of independent performance. Do not substitute training Dice, pooled voxel Dice, or selected favorable slices for this target.

Keep the supplied liver mask. Reference lesions are connected in 3D (26 connectivity) and eligible at maximum axial Feret diameter >=10 mm. Smaller reference tumors contribute neither positive nor negative training labels and are ignored in scoring. Predicted regions have no diameter filter. Healthy liver false positives always count. Tumor-free patients remain part of cohort evaluation; both-empty Dice is 1, otherwise false-positive-only Dice is 0.

The older additions-only method cannot meet 0.65 on the complete nine-patient local cohort: even an oracle adding every eligible reference voxel while retaining all baseline false positives reaches mean Dice only 0.55224. This is a mathematical upper bound using reference labels, **not a model result**. Replacement/removal is now authorized.

## Model and inputs

- Small U-Net with 275,065 parameters at width 12; trained from random initialization.
- Supplied liver bounding box with a physical margin; in-plane resampling to 1.5 mm.
- Five channels: three CT planes approximately 3 mm apart; center-plane HU relative to the median of the entire supplied liver; center-plane supplied liver mask. Tumor labels never enter these channels or the liver intensity reference.
- Patient-balanced patch sampling, including tumor and healthy patches; rotations, reflection, and intensity/noise augmentation.
- Binary cross-entropy plus soft Dice loss, masking small lesions and outside-liver pixels.
- Native-resolution, full-liver validation after interpolating probabilities back to original geometry. Threshold/checkpoint selection uses validation patients only.

## Setup

```bash
python -m pip install -r requirements.txt
# CPU build; use the appropriate PyTorch build for a training GPU if available.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

No model downloads occur in the scripts. The GPU is optional; `--device cpu` is the default.

## Prepare the extended dataset

Put the total labeled cohort under `data/trainingDB`. Supported layouts:

```text
data/trainingDB/imagesTr/liver_123.nii.gz
data/trainingDB/labelsTr/liver_123.nii.gz
```

Or put matched `volume-123.nii[.gz]` and `segmentation-123.nii[.gz]` directly in that directory. Labels: 0 background, 1 liver, 2 tumor. Patient IDs must remain consistent across folders/computers. The extended 20-patient cohort includes existing patients; do not count copies as additional subjects.

```bash
python scripts/explore/train_tumor_net.py prepare \
  --data-dir data/trainingDB --cache results/tumor_net/training20_cache
```

Preparation hashes source files, rejects exact duplicate CTs under different IDs, and saves patient geometry and eligible-lesion counts. Existing completed caches/runs are not overwritten. Keep the source images and labels unchanged throughout a run.

Choose the split **before** training. Use previously unseen added patients for the final test, since existing local patients have already influenced development. Keep every slice from a patient in the same partition. For a small cohort, a practical starting split is 12 training / 4 validation / 4 final test patients, depending on lesion distribution. Preserve these IDs in the experiment record; do not repeatedly try splits to get a better score.

The following is the actual initial local experiment, not the final 20-patient split:

```bash
python scripts/explore/train_tumor_net.py prepare \
  --data-dir data/Selected_database --cache results/tumor_net/local_cache
python scripts/explore/train_tumor_net.py train \
  --cache results/tumor_net/local_cache --output results/tumor_net/pilot_v1 \
  --train 3 57 76 99 101 105 117 --val 9 94 \
  --epochs 40 --steps 50 --threads 6
```

Training saves `run.json`, a history, per-patient validation CSVs, and `best.pt`. Validation checks thresholds 0.3/0.4/0.5/0.6/0.7. These choices are model selection, never independent testing. The stored threshold is reused at evaluation.

```bash
# Explicit development evaluation on the pilot validation patients:
python scripts/explore/train_tumor_net.py evaluate \
  --cache results/tumor_net/local_cache \
  --checkpoint results/tumor_net/pilot_v1/best.pt \
  --cases 9 94 --development --output results/tumor_net/pilot_v1/validation
```

For independent evaluation, omit `--development` and pass only the reserved test IDs with `--cases`. The command rejects training/validation patient IDs and byte-identical development CTs renamed to different IDs. It exports native-geometry NIfTI predictions, per-patient metrics, and a summary. Do not train or adjust thresholds using the reserved test outcomes.

## Research basis

The architecture follows the encoder/decoder and skip-connection idea of [U-Net (Ronneberger et al., 2015)](https://arxiv.org/abs/1505.04597). The small model and physical neighboring-slice inputs are choices for this repository and its available compute, not claims from that paper. [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) is another training-from-scratch framework worth considering for a larger dataset/GPU experiment; it is not installed or used by this implementation.

## Reserve the expanded cohort before model selection

Once `data/trainingDB` is prepared, generate a reproducible split restricted to new patients for final testing:

```bash
python scripts/explore/split_tumor_dataset.py \
  --cache results/tumor_net/training20_cache \
  --previous-cache results/tumor_net/local_cache \
  --output results/tumor_net/training20_split.json
```

With exactly 20 patients this creates 12 training, 4 validation, and 4 test IDs. Use the saved `training_ids` and `validation_ids` with the training command's `--train` and `--val`; use `test_ids` only for final evaluation. The script refuses to overwrite an existing split. The existing local cohort is already explored, so none of those patients can become final-test patients by changing their partition later.

## Preserve coverage during threshold selection

To require a minimum average validation coverage, calibrate the selected checkpoint only on its original validation patients:

```bash
python scripts/explore/calibrate_tumor_net.py \
  --checkpoint results/tumor_net/pilot_v2/candidate_epoch020.pt \
  --cache results/tumor_net/local_cache \
  --output results/tumor_net/pilot_v2/calibration_epoch020 \
  --min-recall 0.7247226488611114
```

That coverage floor is the baseline average on patients 9 and 94, not a universal target for other cohorts. Calibration tests thresholds 0.10 through 0.90 in increments of 0.05 and selects the highest mean Dice meeting the floor. If none meets it, no calibrated checkpoint is saved. Both metrics remain development metrics. Use the resulting `calibrated.pt` unchanged for subsequent evaluation.

The comparison plot script can render reference/baseline/network contours from saved native-volume predictions:

```bash
python scripts/explore/plot_tumor_net.py \
  --data-dir data/Selected_database \
  --prediction-dir results/tumor_net/pilot_v1/validation \
  --baseline-dir results/glcm_classifier/glcm_20261203_v2/local_volumes/intensity_glcm \
  --cases 9 94
```

Plots show the largest eligible-reference area slice and are qualitative illustrations; all reported Dice scores use complete volumes.

## Measured local candidate

The preserved `pilot_v2` epoch-20 checkpoint, calibrated at threshold **0.60**, achieves the following **full-volume validation** results. Patients 9 and 94 were excluded from fitting, but were used to select settings/checkpoints/thresholds. These numbers are not an independent final test.

| Patient | Baseline Dice | Network Dice | Baseline coverage | Network coverage |
| --- | ---: | ---: | ---: | ---: |
| 9 | 0.37034 | 0.78049 | 0.91714 | 0.89660 |
| 94 | 0.40519 | 0.57801 | 0.53230 | 0.56982 |
| Mean | 0.38776 | **0.67925** | 0.72472 | **0.73321** |

Mean false-positive volume falls from 38.61 ml to 8.96 ml. The cohort mean passes the 0.65 development target and improves average coverage, but patient 94 remains below 0.65 and patient 9 loses some coverage. This must not be presented as every patient passing or as proven generalization to new patients.

Training used seven patients (3, 57, 76, 99, 101, 105, 117), 128-pixel patches at 1.5 mm spacing, width 12, and learning rate 0.0005. The earlier 96-pixel experiment reached Dice 0.65853 without a coverage constraint, or 0.64674 when retaining baseline average coverage. Comparing both experiments used the same two validation patients and therefore increases model-selection optimism.

Candidate checkpoint: `results/tumor_net/pilot_v2/calibration_epoch020/calibrated.pt`.
Native masks, individual metrics, paired comparisons, summary and overlays:
`results/tumor_net/pilot_v2/validation_epoch020/`.
The scripts and training dependencies are tracked source files; datasets, caches, and trained checkpoints remain local under the repository's ignored `data/` and `results/` directories. Copy the candidate checkpoint explicitly when transferring it to another PC.

The next required step is to add the extended cohort under `data/trainingDB`, reserve new final-test patients using the split tool, and train/select with the remaining patients. Independent Dice >=0.65 is **not yet established**.
