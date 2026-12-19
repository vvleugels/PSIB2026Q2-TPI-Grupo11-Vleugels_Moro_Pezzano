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

## Evaluación congelada por tamaño de lesión

Para evaluar **todos** los pares de una carpeta con el mismo modelo, sin reentrenar:

```bash
python scripts/explore/evaluate_tumor_sizes.py \
  --data-dir data/trainingDB \
  --checkpoint results/tumor_net/pilot_v2/calibration_epoch020/calibrated.pt \
  --output results/tumor_net/trainingDB_20261205 \
  --workers 3 --threads 2
```

Esta evaluación añade explícitamente las referencias menores de 10 mm al análisis solicitado; no modifica su exclusión durante el entrenamiento ni el umbral congelado. Procesa volúmenes completos, guarda una máscara NIfTI por caso y puede reanudarse con los mismos argumentos. Rechaza la reutilización de una corrida si cambian fuentes, checkpoint o código de evaluación.

Los rangos son `<10 mm`, `10–<20 mm` y `≥20 mm`, según máximo Feret axial de componentes 3D con conectividad 26. El Dice por lesión compara cada referencia con la unión de los componentes predichos completos que la intersectan; una lesión omitida tiene Dice 0. Los componentes predichos que unen varias referencias se señalan y penalizan cada comparación. Las predicciones sin intersección con ninguna referencia se cuentan aparte como falsos positivos y sí penalizan el Dice global por paciente. Por ello, el promedio de Dice por lesión no equivale al Dice global volumétrico.

`dice_by_size.csv` incluye media/mediana por lesión y media de los promedios por paciente, para mostrar ambas ponderaciones. `per_lesion.csv` conserva cada resultado; `per_patient.csv` incluye Dice global con todos los tumores y con la antigua exclusión de referencias <10 mm. `cohorts.csv` distingue entrenamiento, validación y pacientes nuevos para el modelo. No presentar la mezcla completa como una prueba independiente.

## Retraining with 25 selected patients

Run: `results/tumor_net/selected25_20261205/`.

`data/Selected_database` now contains exactly 25 training patients: the original training IDs 3, 57, 76, 99, 101, 105, 117 plus 18 added IDs:
19, 22, 24, 26, 35, 39, 42, 49, 56, 62, 71, 84, 88, 92, 103, 126, 127, 129.
The additions were sampled with seed 2026, six from each eligible reference-tumor-volume tercile, without using previous model scores.

The two previous validation patients, 9 and 94, were moved from Selected_database into `data/Validation_database` to keep all 25 selected patients available for training. The 18 additional image/label pairs were moved from trainingDB; trainingDB consequently has 113 pairs. The complete archive in `data/fullDB` still has all 131 pairs. Both selected-folder metadata files were updated, and original metadata plus the complete movement ledger were retained under the run directory.

Training was restarted from random initialization with the same width-12 network, 128-pixel patches, batch size 8, learning rate 0.0005, seed 2026, and 60 epochs. The larger cohort received 100 steps per epoch (6,000 optimizer steps). The two validation patients remained excluded from fitting. The combined input view under the run directory uses symlinks to the training and validation folders; it does not duplicate subjects. Existing preprocessing was reused only after verifying the CT and reference-mask hashes against the original preprocessing receipts.

The best checkpoint was epoch 60. Validation-only calibration selected threshold 0.90, yielding mean validation Dice 0.68864 and coverage 0.73619 for references >=10 mm. The checkpoint is `calibration/calibrated.pt`; the raw checkpoint is `run/best.pt`. The same 104 patients excluded from this run's training and validation are used for the previous/new model comparison. These patients have already been examined in the earlier full-cohort evaluation, so this is a retrospective comparison, not a newly untouched external test.

`evaluate_tumor_sizes.py --reuse-cache-root results/tumor_net/trainingDB_20261205` can reuse the earlier preprocessing when model/preprocessing code, input hashes, and spacing match. The evaluator reads the current checkpoint epoch and threshold for its report rather than assuming the original pilot configuration.

The 25-patient run's matched evaluation is complete on all 104 excluded patients, with no processing failures. Mean full-volume Dice (all reference tumors) changed from 0.42744 to 0.42639; Dice with references <10 mm ignored changed from 0.42492 to 0.42294. Average coverage of all reference tumors fell from 0.60351 to 0.46597. Mean false-positive volume changed from 13.56 ml to 13.96 ml. Consequently this run does not support replacing the previous model. Both checkpoints remain available. See `results/tumor_net/selected25_20261205/comparison_report.md` and `comparison_summary.json` for the matched comparison and uncertainty intervals.

## Fixed five-fold comparison (December 2026)

The accepted experiment compares the existing sampling/whole-crop recipe,
corrected lesion-balanced 2.5D, and a compact 3D U-Net, all initialized randomly.
The 131-patient cohort has already influenced development; these are internal
excluded-patient results, not an untouched external test.

`prepare_patient_folds.py` verifies CT/label hashes against the saved evaluation
receipts, checks canonical geometry, and freezes five disjoint outer groups.
Each round has 83–84 training, 21 validation, and 26–27 evaluation patients.
Native maximum axial Feret diameters define <10, 10–<20, and ≥20 mm groups.
Small reference lesions are ignored during training/scoped scoring; predictions
are not deleted based on a 10 mm cutoff.

```bash
.venv/bin/python scripts/explore/prepare_patient_folds.py \
  --data data/fullDB \
  --reference-results results/tumor_net/trainingDB_20261205 \
  --output results/tumor_net/fivefold_20261207/patient_folds.json

.venv/bin/python scripts/explore/run_patient_fold.py \
  --folds results/tumor_net/fivefold_20261207/patient_folds.json \
  --fold 0 --recipe corrected --data-dir data/fullDB \
  --cache-root results/tumor_net/trainingDB_20261205 \
  --output results/tumor_net/fivefold_20261207/corrected/fold_0 \
  --epochs 60 --steps 100 --batch 8 --threads 3
```

Use `--recipe baseline` for the legacy sampler and whole-crop inference, or
`--recipe 3d --batch 2` for volumetric training. The 3D defaults are 16×96×96
patches; through-plane spacing and pooling derive from training patients only.
Verify the accelerator environment before long GPU runs. `--benchmark --epochs 1
--steps 10` performs a training-only technical pilot on a few training patients,
with no validation or outer scoring. Pilot checkpoints cannot be evaluated by
the outer-fold evaluator.

The runner saves the configuration, source snapshots, every validation
checkpoint, the selected `best.pt`, and an atomic `last.pt` including optimizer
and random-generator states. Resume using the exact original command plus
`--resume`; changed configuration or source identity is rejected. Completed
training can also be resumed without repeating optimizer updates. Keep CPU/GPU
choice unchanged for a resume. Validation selection uses full-volume mean
scoped Dice and the shared 0.10–0.90 threshold grid, with a lower-threshold tie
break. Coverage is reported separately.

```bash
.venv/bin/python scripts/explore/evaluate_patient_fold.py \
  --checkpoint results/tumor_net/fivefold_20261207/corrected/fold_0/best.pt \
  --folds results/tumor_net/fivefold_20261207/patient_folds.json \
  --cache-root results/tumor_net/trainingDB_20261205 \
  --output results/tumor_net/fivefold_20261207/evaluation/corrected/fold_0
```

Repeat the fixed rounds 0–4 for each recipe. Evaluation restores native geometry,
saves NIfTI predictions and per-case artifact hashes, and uses only each round's
excluded patients. `--resume` verifies completed artifacts before skipping them.
Do not use outer-fold results to select thresholds or change recipes mid-study.

Once all three complete evaluations exist, run `report_patient_folds.py` with
`--folds`, `--baseline`, `--corrected`, `--volumetric` (each evaluation root
containing fold_0 through fold_4), and a fresh `--output`. It requires one
excluded prediction per patient and reports mean patient Dice, coverage,
lesion-size tables including misses, healthy-patient results, FP-volume tails,
and paired patient-bootstrap intervals. The intervals do not remove bias from
prior cohort use or overlapping training sets.

The complete comparison can be queued with bounded CPU concurrency:

```bash
.venv/bin/python scripts/explore/run_segmentation_comparison.py \
  --root results/tumor_net/fivefold_20261207 \
  --cache-root results/tumor_net/trainingDB_20261205
```

This runs one worker per recipe (two CPU threads each), reuses completed training
only after checking its configuration and source identity, resumes partial runs,
and evaluates each selected checkpoint on its fixed excluded patients. A process
lock prevents two comparison drivers from running in the same experiment root.
Recipe/fold logs, training checkpoints, and evaluation receipts remain on disk.
The final report is created only after all fifteen evaluations finish.

GPU device access was unavailable in the implementation session. CPU feasibility
was checked with actual mixed-sampling 3D optimizer updates and full-volume
inference on the largest prepared training case in fold 0. That case took about
85 seconds with two threads under concurrent load. CPU execution was therefore
selected for this comparison within the agreed multi-day budget; this is an
estimate of feasibility, not a promise that every case has that runtime.

The comparison subsequently migrated to the verified local ROCm environment on
the RX 7800 XT. `run_segmentation_comparison_fast.py` uses that environment and
compact validation scoring: native liver indices and eligible reference labels
are cached, and all 17 threshold counts are calculated together. Predictions,
training settings, and threshold selection remain unchanged. This scorer assumes
predictions are restricted to the supplied liver mask, as the fold runner does.
On two native volumes, warm-cache scoring took 0.06–0.08 seconds versus 32–54
seconds for the original scoring, with identical metrics; these timings exclude
network inference and do not represent the speedup of the entire experiment.

Use the same `--root` and `--cache-root` arguments for the fast driver, with the
environment recorded in `gpu_runtime_environment.json`. Stop the existing driver
and its workers before switching. The fast driver archives incomplete older runs
under `before_fast_validation`, preserving checkpoints and source provenance,
and continues from the last complete epoch with optimizer and RNG state restored.
It reuses completed folds and resumes verified evaluation artifacts.
