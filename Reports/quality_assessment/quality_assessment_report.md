# Inspectra-X — Stage 11 Quality Assessment Report

**Notebook:** `Notebooks/11_quality_assessment.ipynb`  
**Model:** existing `Models/trained_models/random_forest_model.joblib` (OneVsRest Random Forest, 4 independent binary outputs), **not retrained**  
**Prediction threshold:** `0.5` (existing approved scikit-learn default; no threshold tuning)  
**Quality categories:** transparent prediction-based defect-burden rules (`QR1–QR4`), frozen before test evaluation  
**Test evaluation:** performed once after rules were frozen

> **Disclaimer:** These categories are prediction-based defect-class burden categories for academic analysis.
> They are **not** official industrial quality grades, severity ratings, or certified inspection results.
> The dataset contains no ground-truth quality label.

---

## 1. Model Verification (Step 1)

- Model file SHA-256 before/after execution: `e1abb63bc690f70d1ece44808960cb13838c96e9fe636ed5bd0f35855aa178db` (re-checked unchanged at end).
- Loaded model type: `OneVsRestClassifier` containing `4` `RandomForestClassifier` estimators.
- Deserialization warnings: **No warnings**.
- `n_features_in_ = 15`; feature order matches the approved Stage 4 list exactly:
  `GLCM_Contrast, GLCM_Correlation, GLCM_Energy, LBP_Histogram_Entropy, Gabor_Response_Energy, Canny_Edge_Density, Sobel_Edge_Magnitude_Mean, Laplacian_Edge_Variance, Connected_Component_Count, Largest_Component_Solidity, Defect_Aspect_Ratio, Skeleton_Branching_Complexity, Image_Entropy, SSIM_to_Reference, Fourier_Peak_Frequency`.
- Output classes `[0, 1, 2, 3]` with 4 independent binary outputs; `predict()` shape `(n, 4)` and `predict_proba()` shape `(n, 4)` verified on all splits; probabilities finite in `[0, 1]`.

---

## 2. Multi-Label Classification Analysis (Steps 2–3, updated once for test in Step 6)

| Split | N_Images | Subset_Accuracy | Hamming_Loss | Macro_F1 | Micro_F1 | Weighted_F1 | Macro_ROC_AUC | Micro_ROC_AUC |
|---|---|---|---|---|---|---|---|---|
| train | 8,797 | 0.9783 | 0.0054 | 0.9574 | 0.9811 | 0.9814 | 0.9996 | 0.9997 |
| validation | 1,885 | 0.7740 | 0.0678 | 0.5978 | 0.7428 | 0.7377 | 0.9330 | 0.9608 |
| test | 1,886 | 0.7667 | 0.0691 | 0.5975 | 0.7365 | 0.7301 | 0.9458 | 0.9641 |

### Test set per-class metrics (held-out, N = 1,886)

| Class | Support_Pos | TP | FP | FN | TN | Precision | Recall | F1_Score | Specificity | ROC_AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Class_1 | 135 | 76 | 22 | 59 | 1,729 | 0.7755 | 0.5630 | 0.6524 | 0.9874 | 0.9598 |
| Class_2 | 37 | 22 | 28 | 15 | 1,821 | 0.4400 | 0.5946 | 0.5057 | 0.9849 | 0.9801 |
| Class_3 | 773 | 591 | 112 | 182 | 1,001 | 0.8407 | 0.7646 | 0.8008 | 0.8994 | 0.9284 |
| Class_4 | 120 | 39 | 22 | 81 | 1,744 | 0.6393 | 0.3250 | 0.4309 | 0.9875 | 0.9149 |

### Minority Class_2 focus

| Split | Support_Pos | Prevalence_Pct | TP | FP | FN | TN | Precision | Recall | F1_Score | ROC_AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 173 | 1.9700 | 173 | 37 | 0 | 8,587 | 0.8238 | 1.0000 | 0.9034 | 0.9996 |
| validation | 37 | 1.9600 | 19 | 20 | 18 | 1,828 | 0.4872 | 0.5135 | 0.5000 | 0.9261 |
| test | 37 | 1.9600 | 22 | 28 | 15 | 1,821 | 0.4400 | 0.5946 | 0.5057 | 0.9801 |

**Class_2 imbalance:** Class_2 has only **37** positive test images
(1.96% prevalence; 1,849 negatives). On test the model reaches
Precision **0.4400**, Recall **0.5946**, F1 **0.5057**, ROC-AUC
**0.9801**, with `TP=22`, `FP=28`,
`FN=15`, `TN=1821`. Recall/F1 remain low relative to majority classes, so
Class_2 predictions should be treated cautiously. Thresholds were not tuned on test.

---

## 3. Frozen Quality Assessment Rules (Step 4)

Rule inputs are **only the four binary Random Forest predictions at threshold 0.5**. Ground-truth labels, cluster IDs,
image metadata and probability magnitudes are not rule inputs (probabilities appear only in explanation text).

| Rule_ID | Quality_Category | Frozen_Condition | Train_Count | Train_Pct | Validation_Count | Validation_Pct | Test_Count | Test_Pct |
|---|---|---|---|---|---|---|---|---|
| QR1 | No predicted defects | Predicted defect class count k = 0 | 4,075 | 46.323 | 1,019 | 54.058 | 1,027 | 54.454 |
| QR2 | Low predicted defect burden | Predicted defect class count k = 1 | 4,307 | 48.960 | 808 | 42.865 | 806 | 42.736 |
| QR3 | Moderate predicted defect burden | Predicted defect class count k = 2 | 412 | 4.683 | 58 | 3.077 | 53 | 2.810 |
| QR4 | High predicted defect burden | Predicted defect class count k >= 3 | 3 | 0.034 | 0 | 0.000 | 0 | 0.000 |

**Reasoning:** QR1–QR4 map predicted defect-class count `k = 0, 1, 2, >=3` to four ordered descriptive burden
categories. The categories describe how many defect classes the Random Forest predicts positive, **not** physical
defect area or severity; `Class_3` alone is more common than most multi-label combinations, so more predicted labels
is not automatically physically worse. Rules were frozen (`RULES_FROZEN = True`) before any test evaluation.

### Predicted quality-category distribution (counts)

| Quality_Assessment | test | train | validation |
|---|---|---|---|
| No predicted defects | 1,027 | 4,075 | 1,019 |
| Low predicted defect burden | 806 | 4,307 | 808 |
| Moderate predicted defect burden | 53 | 412 | 58 |
| High predicted defect burden | 0 | 3 | 0 |

### Predicted quality-category distribution (%)

| Quality_Assessment | test | train | validation |
|---|---|---|---|
| No predicted defects | 54.454 | 46.323 | 54.058 |
| Low predicted defect burden | 42.736 | 48.960 | 42.865 |
| Moderate predicted defect burden | 2.810 | 4.683 | 3.077 |
| High predicted defect burden | 0.000 | 0.034 | 0.000 |

---

## 4. K-Means Integration Evaluation (Step 5; Training/Validation Only)

The Stage 10 `clustering_scaler.joblib` + `kmeans_model.joblib` were loaded read-only and applied via native
`predict()`; cluster IDs were treated as arbitrary group labels, never as severity. Validation-only comparison
against the explicitly defined reference burden tier:

| Approach | Exact_Tier_Match | Within_One_Tier | Mean_Abs_Tier_Diff | Quadratic_Weighted_Kappa | Macro_F1_vs_Reference |
|---|---|---|---|---|---|
| RF-only | 0.8069 | 0.9889 | 0.2042 | 0.6414 | 0.6008 |
| RF + KM-A (escalate Cluster 0 when predicted count >= 1) | 0.7188 | 0.9798 | 0.3013 | 0.5826 | 0.4019 |
| RF + KM-B (escalate Cluster 0 always) | 0.6854 | 0.9809 | 0.3337 | 0.5415 | 0.3866 |
| RF + KM-C (escalate Cluster 1 when predicted count == 2) | 0.8021 | 0.9639 | 0.2345 | 0.5877 | 0.4140 |

Associated association diagnostics (bias-corrected Cramér's V):

| Split | Association | Bias_Corrected_Cramers_V |
|---|---|---|
| validation | Cluster_vs_Predicted_Burden_Tier | 0.1763 |
| validation | Cluster_vs_Reference_Burden_Tier | 0.1283 |
| validation | RF_Predicted_Tier_vs_Reference_Tier | 0.5082 |
| validation | RF_plus_Cluster_Crossed_Tier_vs_Reference_Tier | 0.5091 |
| validation | Conditional_Cluster_vs_Reference_Within_Predicted_Tier_0 | 0.0000 |
| validation | Conditional_Cluster_vs_Reference_Within_Predicted_Tier_1 | 0.0759 |
| validation | Conditional_Cluster_vs_Reference_Within_Predicted_Tier_2 | 0.0000 |

**Decision:** **Not integrated - retain Random Forest-only assessment (no candidate improved validation agreement)** (`INTEGRATE_KMEANS = False`). No K-Means context candidate met the
pre-declared validation criterion (exact-tier improvement >= +0.01 without lowering within-one agreement or
increasing mean absolute tier difference). Cluster context adds no reliable improvement to the prediction-based
assessment, so the final approach is **Random Forest-only**; `Cluster_ID` is not present in `final_predictions.csv`.
No test clustering or test labels were used for this decision.

---

## 5. Final Held-Out Test Evaluation (Step 6; Rules Frozen; Evaluated Once)

### Classification performance on test

Subset Accuracy **0.7667**, Hamming Loss **0.0691**,
Macro-F1 **0.5975**, Micro-F1 **0.7365**, Weighted-F1
**0.7301**, Macro ROC-AUC **0.9458**, Micro ROC-AUC
**0.9641** (matches the verified Stage 9 Random Forest evaluation).

### Agreement with the explicit reference burden tier

The reference tier is derived from true defect-label count (`0, 1, 2, >=3` true labels -> tiers 0–3). It is an
explicit evaluation reference only, **not** official quality ground truth.

| Split | N_Images | Exact_Tier_Match | Within_One_Tier | Mean_Abs_Tier_Diff | Quadratic_Weighted_Kappa | Macro_F1_vs_Reference |
|---|---|---|---|---|---|---|
| train | 8,797 | 0.9783 | 1.0000 | 0.0217 | 0.9667 | 0.8977 |
| validation | 1,885 | 0.8069 | 0.9889 | 0.2042 | 0.6414 | 0.6008 |
| test | 1,886 | 0.7959 | 0.9894 | 0.2147 | 0.6270 | 0.6184 |

Test exact-tier agreement **0.7959**, within-one-tier agreement
**0.9894**, mean absolute tier difference **0.2147**
(validation exact **0.8069**, within-one **0.9889**,
mean absolute tier difference **0.2042**).

### Test agreement matrix (rows = reference burden tier; columns = predicted category counts)

| Reference_Tier_Label | No predicted defects | Low predicted defect burden | Moderate predicted defect burden | High predicted defect burden |
|---|---|---|---|---|
| Tier 0 (0 true labels) | 804 | 85 | 2 | 0 |
| Tier 1 (1 true label) | 205 | 683 | 37 | 0 |
| Tier 2 (2 true labels) | 18 | 38 | 14 | 0 |
| Tier 3 (3-4 true labels) | 0 | 0 | 0 | 0 |

---

## 6. Limitations

- **No official quality ground truth exists**; the reference burden tier is a proxy derived from true defect-label
  count, and agreement with it is not accuracy against an industrial quality standard.
- Predicted defect-class count is a coarse burden proxy; it is not physical defect area, severity, or acceptance grade.
- Probabilities are Random Forest one-vs-rest outputs and are only used in explanations; they are not assumed calibrated.
- **Class_2 is severely imbalanced** (37 positive test images, 1.96% prevalence) and has low recall/F1; false negatives
  there can shift an image into "No predicted defects" or a lower burden category.
- Multi-label predictions are correlated across classes; threshold 0.5 was kept unchanged from earlier stages, with no
  validation-only evidence for a principled adjustment.
- K-Means clustering did not improve prediction-based assessment on validation and was not integrated.
- No deep learning was used anywhere in this stage; no existing model or dataset was modified.

---

## 7. Outputs

**Reports (`Reports/quality_assessment/`):**
`final_predictions.csv`, `train_predictions.csv`, `validation_predictions.csv`, `test_predictions.csv`,
`all_predictions.csv`, `quality_distribution.csv`, `quality_assessment_evaluation.csv`, `quality_rule_summary.csv`,
`quality_assessment_report.md`, `model_verification.csv`, `prediction_interface_verification.csv`,
`classification_metrics_by_split.csv`, `classification_class_wise_metrics_by_split.csv`,
`class_imbalance_summary.csv`, `kmeans_integration_evaluation.csv`, `kmeans_integration_association.csv`,
`reference_burden_agreement_metrics.csv`, `reference_burden_agreement_matrix.csv`.

**Visualizations (`Reports/quality_assessment/visualizations/`):**
`quality_distribution.png`, `predicted_defect_distribution.png`, `class_probability_distribution.png`,
`quality_assessment_comparison.png`.

`final_predictions.csv` contains the held-out **test split only** (`1,886` rows, one row per test image) with required
columns: `ImageId`, four `Class_i_Prediction`, four `Class_i_Probability`, `Quality_Assessment`,
`Assessment_Explanation`. `all_predictions.csv` combines all `12,568` images with a `Split` column;
`Cluster_ID` is omitted because clustering was not integrated.
