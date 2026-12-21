> **Nota (21 de diciembre de 2026).** Este es el plan original (nueve pacientes, solo adiciones) y se conserva como registro. Lo que se implementó y sus resultados están en [GLCM_IMPLEMENTATION.md](GLCM_IMPLEMENTATION.md): la base pasó a 21 pacientes y la variante elegida descarta componentes, en lugar de solo agregar regiones.

Improve segmentation of liver tumors at least 10 mm in diameter using a small supervised classifier with local GLCM texture and intensity features. Tumors below 10 mm are outside the classification focus. Preserve the current predictions and add tumor regions within the supplied liver mask. Success requires better target-tumor coverage and mean per-patient Dice than the unchanged baseline.

# In scope

- Add supervised texture-based detection of tumors at least 10 mm in diameter within the supplied liver mask, preserving all baseline detections.

- Compare energy-based and combined-feature approaches during development on the nine active local patients.

- Develop on selected slices, then evaluate complete volumes from different patients on the other PC using frozen settings.

# Priority and proposed direction

**Confirmed priority:** Recover missed or partly detected tumors with diameter at least 10 mm. Tumors below 10 mm are outside the classification focus; exactly 10 mm remains in scope.

**Proposed diameter contract:** Use each three-dimensional reference lesion's maximum axial Feret diameter in physical millimetres, consistent with the current final run-summary convention. Measure the largest in-plane voxel-center distance over all axial slices, using image spacing. Freeze 3D connectivity explicitly. Do not mix this measure with the equivalent-sphere diameter used elsewhere in dataset summaries. Determine eligibility from the complete lesion before slice sampling, retaining its narrow end slices.

**Confirmed cutoff application: training and evaluation only.** Reference lesions below 10 mm receive an ignore label for training targets and primary evaluation, not a healthy label. The image and local GLCM feature computation remain unchanged by tumor labels; a window may legitimately include mixed tissue. Reference diameter is used for sample eligibility and evaluation only, never as a prediction-time feature. Do not add a 10 mm diameter filter to predictions. Preserve all baseline detections and permit classifier additions of any predicted diameter, subject to the separately tuned ordinary cleanup. A small prediction on genuine healthy tissue still counts as a false positive; its predicted size is not grounds to ignore it.

**Accepted approach:** A small supervised classifier is allowed. Its purpose is to improve tumor detection and mask completeness alongside existing image-processing techniques.

**Confirmed boundary:** Keep the supplied liver mask as an input for the first version. Automatic liver segmentation is out of scope. The classifier predicts tumor within that mask; results must be described as conditional on a supplied liver region.

**Proposed classifier:** Evaluate local texture across the supplied liver region, including areas outside the current Otsu tumor mask. Combine local GLCM features with HU intensity and optionally the Otsu result as evidence. Regularized logistic regression is a proposed first model; exact features and window parameters will be selected using development patients.

**Confirmed fusion rule: additions only.** Let B be the unchanged baseline mask and A be cleaned classifier additions inside the supplied liver mask. The final mask is B union A. Clean additions before the final union; do not apply a later operation that can remove baseline pixels. Additions may touch existing detections or form new disconnected regions. Verify that every baseline pixel survives.

This guarantees nondecreasing tumor pixel recall against the same reference, but does not guarantee better Dice or lesion counts. False-positive voxel volume also cannot decrease. Added regions can merge components, so component-count metrics require interpretation alongside false-positive volume.

**Confirmed success criterion:** Improve coverage of target tumors (diameter at least 10 mm) and mean per-patient Dice compared with the unchanged baseline on the same held-out volumes. Proposed scoped scoring: ignore reference voxels belonging to tumors below 10 mm in both prediction and reference before computing primary Dice and coverage; do not relabel them as healthy tissue. Continue counting predictions on genuine healthy tissue as false positives. Use the identical ignore mask for baseline and hybrid. Report patients without qualifying lesions separately, including cases with only small tumors, and report per-patient changes. Show target-lesion sensitivity and false-positive volume/counts, with 10–20 mm and at-least-20 mm groups. Coverage alone is insufficient.

Report uncertainty and effect sizes rather than treating any tiny observed increase as proven generalization. Do not change thresholds after inspecting final test results. If the target is not met, retain the baseline and report the negative result.

# Initial assessment

Energy is a promising candidate, but the supplied plot does not establish the best predictive feature. Liver and tumor values overlap across patients, and significant paired differences do not establish classification accuracy. Proposed evaluation: compare single-feature baselines with a small combined model, keeping each patient's samples together during validation.

# Existing pipeline and evaluation

The current final pipeline applies HU windowing, Gaussian smoothing, dark-class Otsu thresholding, and morphology inside a supplied liver mask (src/psib/final/pipeline.py). Evaluation currently uses a reference liver mask. Existing GLCM analysis uses reference tissue masks, so its results do not directly validate classification of automatically generated candidates.

The added classifier must search beyond the existing Otsu mask. Classifying or filtering existing candidates alone cannot recover wholly missed lesions, so it does not meet the chosen scope.

**Confirmed evaluation scope:** Start with selected slices for a pilot, then evaluate complete liver volumes from held-out patients. The slice pilot is exploratory because current selection depends on reference tumor burden.

**Available local data:** The active dataset at /home/zenith/Documents/PSIB/TPI/data/Selected_database contains nine matched CT/mask pairs: patients 3, 9, 57, 76, 94, 99, 101, 105, and 117. The release folder repeats these IDs and is not an independent cohort. A ZIP directory lists an additional patient 45, but that case has not been extracted or validated; its omission is unexplained. Current scope uses the nine active pairs. Many windows from these scans still represent only nine independent patients.

**Confirmed patient separation and graph provenance:** The other PC contains different patients, and the supplied GLCM graphs used only local patients. Keep local patients for development and reserve the other PC's patients for final evaluation. Verify IDs in the eventual test manifest. The graphs therefore have not used those test patients for feature exploration. Exact graph measurements and extraction settings are still unverified; any local reproduction will record its settings.

**Proposed development procedure:** Leave one local patient out at a time for feature, model, and threshold selection, keeping every slice/window from that patient outside that fold's training. Once settings are frozen, refit on all nine local patients. Development cross-validation is used for tuning and is not an unbiased final performance claim. Evaluate complete volumes on the other PC with the frozen model. Remote access or data transfer is not yet arranged; a reproducible model/configuration bundle and evaluation command can support running there.

Compare the unchanged baseline and hybrid method on the same evaluation patients. Report Dice, tumor pixel recall, lesion sensitivity, and false positives per patient, with results by lesion size. Train thresholds, scaling, and feature selection only on development patients. Samples must match the prediction unit: whole reference-tissue averages are not interchangeable with local windows.

# Code-review findings affecting validation

The saved nine-patient 2D evaluation reports mean tumor pixel coverage of 71.6% across eight tumor-positive patients; cases 3 and 94 have 40.6% and 54.4% coverage. These are exploratory local results, not evidence of generalization. Source: results/segmentation/20261203-162042/metrics_per_case.csv.

Potential loss points include dark-class Otsu, opening with radius 2, and removal of components under 50 pixels. The final outputs cannot establish which stage caused individual misses. A stage-by-stage coverage audit should accompany the texture comparison, including coverage before and after cleanup.

Existing exploratory hybrid code can add candidates, but its default disjoint rule rejects candidates touching the baseline mask, preventing extension of partial detections. Any proposed fusion must allow recovery of both disconnected lesions and missing portions of existing detections.

Training labels may come from reference tumor annotations. Prediction features must be computed without access to those tumor labels. Keep patient groups separate and report the assumed source of the liver mask.

# Open questions

No scope questions remain. The revised whole plan is ready for review and acceptance. Proposed diameter measurement, model, feature contract, and validation procedure are specified below and above for review. Exact window and classifier settings remain development choices. Remote dataset paths, environment, patient count, and execution handoff will be verified before final testing; they do not block local implementation once requested.

# Proposed technical design and implementation sequence

These details are proposed for whole-plan review. Implementation starts only after explicit instruction.

## 1. Freeze the baseline and data manifest

Record the nine active local patient IDs, CT/mask paths, geometry, label meanings, baseline configuration, code revision, and package versions. Check CT/label shape, orientation, spacing, and valid label values. Keep patient 45 out unless separately recovered and reviewed. Compute reference lesion IDs and diameter eligibility on complete volumes before selecting slices. Record qualifying lesion counts and valid class counts per development fold; do not silently train a fold with insufficient classes after exclusion. Create patient-grouped development folds and deterministic sampling seeds. Record baseline masks and metrics without modifying baseline behavior.\
Verification: every CT has its matching mask, no patient crosses a development fold, and the existing predictor reproduces its baseline output.

## 2. Audit where coverage is lost

On local pilot slices, measure coverage of qualifying tumors after thresholding and after each morphology step. Include lesions near the 10 mm cutoff, partial detections, and slices without qualifying tumors. A narrow end slice of a qualifying lesion stays in scope. Keep this diagnostic separate from baseline changes: the first hybrid still preserves the original final baseline mask.\
Verification: report which stages remove target-tumor pixels, with before/after overlays. Do not infer stage-specific causes from final masks alone.

## 3. Extract local features with one training and prediction contract

Predict the center pixel using a surrounding two-dimensional window, evaluated throughout the supplied liver mask. Reference tumor labels are used only to assign training targets and evaluate results. GLCM pair membership depends on the local window and liver mask, never on the reference tumor mask.\
Start from the existing symmetric, masked 16-level GLCM implementation. Evaluate a small predefined set of window sizes on development data. Freeze intensity clipping, quantization, smoothing choice, offsets, angle aggregation, physical window/offset interpretation, and boundary handling in the model configuration. Existing pixel offsets must not silently change meaning across scans with different spacing.\
Candidate inputs: center HU, local mean and standard deviation, GLCM energy, homogeneity, entropy, contrast, and correlation. Do not add ASM as an ostensibly independent alternative to energy. Otsu information may be included as an additional feature but never a search gate.\
Windows with insufficient valid pixel pairs abstain from adding a prediction; preserve baseline output. Set and record the minimum pair requirement on development data. Cache features by patient and extraction configuration and process images in bounded-memory chunks.\
Verification: synthetic textures give expected features; training and prediction extract identical features; changing tumor labels cannot change feature values; valid mask/boundary behavior is tested. Profile one representative slice before committing to full-volume computation.

## 4. Train a compact model and compare feature sets

Proposed first model: a StandardScaler followed by L2-regularized logistic regression. Fit the scaler and classifier only on training patients in each fold. Sample training windows with bounded contributions per patient, including interiors and boundaries of qualifying tumors and genuine healthy tissue; omit training targets whose center lies in a reference tumor below 10 mm instead of assigning them a healthy label; handle class imbalance using a documented sampling/weighting strategy. Validation uses whole selected liver slices, not a balanced sample.\
Use leave-one-patient-out development across the nine patients. Keep the parameter search small. Compare the unchanged baseline, an intensity-only additive classifier, energy-only additions, and intensity plus GLCM additions. This distinguishes benefits from supervised intensity fitting versus benefits from texture.\
Select classifier settings, feature set, score threshold, and cleanup using development predictions and final hybrid-mask metrics. These cross-validation results guide selection; they are not the final unbiased test. Scores are ranking/decision scores, not clinically calibrated probabilities.\
Verification: fold manifests and fit metadata prove separation; report per-patient results for each comparison and ensure the texture model adds value beyond the intensity-only control.

## 5. Add predictions while preserving the baseline

Threshold the classifier score inside the liver mask, clean the proposed additions, and combine them with the unchanged baseline:\
final_mask = baseline_mask OR cleaned_additions.\
Allow both new disconnected regions and extensions touching existing detections. Do not apply a 10 mm diameter filter to baseline predictions or additions; the cutoff is solely for reference-based training and evaluation. Do not apply destructive cleanup after this union. Leave invalid-feature regions at their baseline result.\
Use a single predictor interface compatible with make_predictor and the runner's injected-predictor path; the final runner currently duplicates preprocessing, so changing pipeline.py alone is insufficient. Keep the baseline mode available.\
Verification: baseline_mask is a subset of final_mask for every case; additions stay inside the liver; no-addition predictions reproduce the baseline; tests cover touching additions, disconnected additions, and invalid windows.

## 6. Complete local validation and freeze the artifact

After the selected-slice pilot, check full local volumes for runtime, memory, slice consistency, and false detections before the final test. Any local volume predictions used to compare performance must come from a model that excluded that patient; refitted training-set predictions are not validation.\
Choose the final configuration using local development only, then fit on all nine local patients. Save the fitted scaler/model, feature schema, preprocessing and spacing rules, threshold, cleanup settings, development IDs, versions, and fold results as a reproducible bundle.\
Verification: reload the bundle and reproduce predictions; validate schema/version mismatches; preserve baseline and hybrid outputs separately.

## 7. Evaluate frozen predictions on the other PC

Provide a documented evaluation command and configuration for full-volume prediction using that PC's CT scans, supplied liver masks, and reference tumor labels. The user can run the bundle there; remote execution is not currently available or authorized. Verify that test IDs do not overlap development IDs.\
Measure baseline and hybrid on identical volumes. Primary outcomes are mean per-patient target-tumor pixel recall among patients with qualifying tumors and mean per-patient scoped Dice across the test cohort. Apply the same reference-small-tumor ignore mask to baseline and hybrid scoring; retain penalties for false predictions on genuine healthy tissue. Define Dice as 1 for two empty masks and 0 for a false-positive mask on an empty reference; also report qualifying-tumor, small-tumor-only, and tumor-free subgroups separately.\
Report paired changes, patient-level uncertainty when cohort size permits, lesion sensitivity with a fixed lesion-matching rule, lesion-size results, false-positive volume, false-positive lesion counts, and representative overlays. Define connectedness, matching, and size bins before testing. Improvements are observed evidence with uncertainty, not a guarantee of clinical generalization.\
Success requires both coverage and mean Dice to improve. If either fails, retain the original baseline and report the result. Do not retune on the final test and still describe it as untouched.

# Deliverables and boundaries

Deliverables: reproducible patient/fold manifest, local feature extractor, fitted additive classifier, baseline-compatible predictor, pilot comparisons, model/configuration bundle, full-volume evaluation command, and comparative report when test outputs are available.\
Classification of tumors below 10 mm, automatic liver segmentation, removal of baseline detections, neural networks, and access to the other PC are outside this first version. Final test results depend on running the frozen bundle against the remote data; local completion alone does not establish success.

# Technical references

Use the installed compatible scikit-learn version and record it. The proposed scaler/classifier pipeline follows the [preprocessing guidance](https://scikit-learn.org/stable/modules/preprocessing.html), and patient folds follow [LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html).
