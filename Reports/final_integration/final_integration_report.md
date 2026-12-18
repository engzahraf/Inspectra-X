# Inspectra-X — Phase 4 Final Integration Report

**Date:** 2026-12-19  
**Scope:** Final inference integration, end-to-end verification, and project closure for Stages 1–11.  
**Status:** PASS — all integration checks passed

> **Disclaimer:** Quality categories are transparent prediction-based defect-burden categories, not official industrial quality grades or certified inspection results. No deep learning component exists in this project.

---

## 1. Executive Summary

- A reusable traditional-ML inference module was implemented at `Inference/inference_pipeline.py` and exercised by `Inference/run_final_integration.py`.
- All **1,886 held-out test raw images** (`Dataset/train_images/*.jpg`, 1600×256×3 uint8) were processed end-to-end: Stage 3 grayscale preprocessing → Stage 4 extraction of the **15 approved handcrafted features** → saved **Random Forest** (`Models/trained_models/random_forest_model.joblib`, loaded read-only) → frozen **Stage 11 quality rules QR1–QR4**.
- End-to-end run time on this machine: **86.97 seconds** with **8 worker threads** (46.1 ms/image effective, 21.7 images/s). This is an illustrative local CPU timing, not a production benchmark.
- Re-extracted test features matched the saved Stage 4 test features on all 1,886 images with **maximum absolute difference 7.276e-12** (tolerance `1e-9`).
- Fresh end-to-end test predictions matched `Reports/quality_assessment/final_predictions.csv`:
  - **0** binary prediction mismatches across 4 classes × 1,886 images,
  - maximum probability difference **4.441e-16**,
  - **0** quality-category mismatches,
  - **0** explanation-text mismatches.
- Validation suite: **31/31 checks passed**, **0 failed**.

---

## 2. Environment and Verified Artifacts

- Python **3.10.11**; pandas **2.3.3**; NumPy **2.2.6**; scikit-learn **1.7.2**; joblib **1.6.0**; OpenCV **5.0.0**; scikit-image **0.25.2**.
- Git branch `feature/ml-pipeline` at `221f06e`; tracked modified files: `0`; staged files: `0`. No commit or push was performed.
- Protected artifacts checked by SHA-256 before and after integration: **30/30 unchanged** (models, clustering artifacts, datasets, Features CSV, Stage 9/11 outputs, reference asset, notebooks 02–11).

### 2.1 Trained model inventory

| Model_Key | Algorithm | Model_Type | n_features_in_ | Feature_Order_Exact | Multilabel | n_classes_ | Deserialization_Warnings | Stage9_Test_Macro_F1 | Stage9_Test_Micro_F1 | Role_In_Final_Pipeline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest_model | Random Forest Classifier | OneVsRestClassifier | 15 | True | True | 4 | 0 | 0.5975 | 0.7365 | Primary multi-label classifier (Stages 8-11, Phase 4 inference) |
| xgboost_model | XGBoost Classifier | OneVsRestClassifier | 15 | True | True | 4 | 0 | 0.5898 | 0.7267 | Benchmark comparison only (Stages 8-9); not loaded by final inference pipeline |
| knn_model | K-Nearest Neighbors (KNN) | OneVsRestClassifier | 15 | True | True | 4 | 0 | 0.5054 | 0.6826 | Benchmark comparison only (Stages 8-9); not loaded by final inference pipeline |
| logistic_regression_model | Logistic Regression | OneVsRestClassifier | 15 | True | True | 4 | 0 | 0.3572 | 0.4588 | Benchmark comparison only (Stages 8-9); not loaded by final inference pipeline |
| svm_model | Support Vector Machine (SVM) | OneVsRestClassifier | 15 | True | True | 4 | 0 | 0.4835 | 0.6072 | Benchmark comparison only (Stages 8-9); not loaded by final inference pipeline |

All five models load with **0 warnings** under the active environment. Only `random_forest_model.joblib` is integrated into inference; the other four remain benchmark comparison models from Stage 9. Full hashes and configuration are in `model_and_environment_summary.csv` and `model_artifact_inventory.csv`.

---

## 3. End-to-End Test Inference and Parity Evidence

### 3.1 Preprocessing parity

On a deterministic 64-image test sample, `Inference/inference_pipeline.py` reproduced the saved Stage 3 processed grayscale PNGs **byte-for-byte at array level**: 64/64 exact equality, maximum absolute pixel difference `0`. Evidence: `preprocessing_parity_sample.csv`.

### 3.2 15-feature parity (all 1,886 test images)

| Feature | Max_Abs_Diff | Mean_Abs_Diff | RMSE | All_Within_Tolerance |
| --- | --- | --- | --- | --- |
| GLCM_Contrast | 1.77636e-15 | 7.10409e-17 | 2.3851e-16 | True |
| GLCM_Correlation | 1.11022e-16 | 3.39954e-17 | 6.1395e-17 | True |
| GLCM_Energy | 1.11022e-16 | 3.18983e-17 | 4.43311e-17 | True |
| LBP_Histogram_Entropy | 8.88178e-16 | 7.92344e-17 | 2.05982e-16 | True |
| Gabor_Response_Energy | 7.27596e-12 | 2.10465e-13 | 5.85254e-13 | True |
| Canny_Edge_Density | 0 | 0 | 0 | True |
| Sobel_Edge_Magnitude_Mean | 1.42109e-14 | 9.90135e-16 | 2.54459e-15 | True |
| Laplacian_Edge_Variance | 7.27596e-12 | 1.21418e-13 | 4.68253e-13 | True |
| Connected_Component_Count | 0 | 0 | 0 | True |
| Largest_Component_Solidity | 1.11022e-16 | 5.8425e-18 | 1.84016e-17 | True |
| Defect_Aspect_Ratio | 7.10543e-15 | 8.3826e-17 | 3.97758e-16 | True |
| Skeleton_Branching_Complexity | 9.71445e-17 | 3.8427e-17 | 4.81746e-17 | True |
| Image_Entropy | 1.77636e-15 | 4.45031e-17 | 1.95231e-16 | True |
| SSIM_to_Reference | 9.71445e-17 | 2.84399e-17 | 4.04389e-17 | True |
| Fourier_Peak_Frequency | 9.36751e-17 | 2.11092e-19 | 4.10329e-18 | True |

Overall maximum absolute difference across all features and images: **7.276e-12** (tolerance `1e-9`). Evidence: `feature_parity_by_feature.csv`.

**Determinism note:** OpenCV 5.0 Canny output is thread-count dependent at a small level (~10⁻⁴ edge-density difference) when OpenCV internal threading is enabled. Notebook 04 full extraction set `cv2.setNumThreads(1)`; the inference pipeline now enforces single-threaded OpenCV during extraction (restoring the previous setting afterwards), achieving the parity above.

### 3.3 Prediction parity against Stage 11

| Check | Expected | Observed | Passed | Details |
| --- | --- | --- | --- | --- |
| Schema matches Stage 11 final_predictions.csv (11 required columns) | exact schema | ['ImageId', 'Class_1_Prediction', 'Class_2_Prediction', 'Class_3_Prediction', 'Class_4_Prediction', 'Class_1_Probability', 'Class_2_Probability', 'Class_3_Probability', 'Class_4_Probability', 'Quality_Assessment', 'Assessment_Explanation'] | True |  |
| ImageId content and order match test split | 1,886 aligned IDs | 1886 IDs; aligned=True | True |  |
| Four binary predictions exact match on all 1,886 rows | 0 mismatching binary cells | 0 mismatches ({'Class_1_Prediction': 0, 'Class_2_Prediction': 0, 'Class_3_Prediction': 0, 'Class_4_Prediction': 0}) | True |  |
| Predicted probabilities match Stage 11 outputs | max abs diff <= 1e-12 | 4.441e-16 | True |  |
| Frozen quality categories exact match | 0 mismatches | 0 mismatches | True |  |
| Assessment_Explanation exact match | 0 mismatches | 0 mismatches | True |  |

Evidence: `prediction_parity_summary.csv`; end-to-end predictions saved separately as `pipeline_test_predictions.csv` (it is identical to `Reports/quality_assessment/final_predictions.csv`, the canonical Stage 11 output).

### 3.4 CLI and Python API verification

- Raw-image CLI verified on 5 test images with 2 workers: exact agreement with canonical final predictions (`cli_smoke_predictions.csv`).
- Precomputed-feature CLI verified on all 1,886 test rows: exact binary predictions, probability max difference ≤ 1e-12, and exact quality categories.
- Python API: `load_pipeline()` → `predict_images(paths, image_ids=...)` returns `(features_df, predictions_df)`; `predict_features(df)` runs with precomputed features.
- Pipeline source contains **0** `.fit(` calls and **0** `joblib.dump` calls; all artifacts are loaded read-only.

---

## 4. Optional Descriptive Clustering Component

- Stage 10 artifacts (`Models/clustering/clustering_scaler.joblib`, `kmeans_model.joblib`, `clustering_pca.joblib`) were loaded read-only and exposed through the separate method `apply_descriptive_clustering(features)`.
- On all 1,886 test images, `Descriptive_Cluster_ID` matched Stage 10 test `Cluster_ID` with **0 mismatches** (aligned=True). Test cluster sizes: Cluster 0 = **318** (16.86%), Cluster 1 = **1568** (83.14%). Evidence: `descriptive_clusters_test.csv`.
- **Clustering is NOT integrated into the quality assessment.** Stage 11 validation-only comparison (reference burden tier from true label count, not official quality ground truth) retained RF-only:
  - RF-only exact tier match **0.8069** (within-one 0.9889; mean abs tier diff 0.2042);
  - KM-A 0.7188, KM-B 0.6854, KM-C 0.8021.
- Cluster IDs are never inputs to QR1–QR4 and do not appear in `final_predictions.csv` (11 columns, no `Cluster_ID`).

---

## 5. Consistency of Frozen Stage 9/11 Results

### 5.1 Random Forest test metrics (recomputed from final predictions)

| Metric | Value |
| --- | ---: |
| Subset Accuracy | 0.7667 |
| Hamming Loss | 0.0691 |
| Macro Precision | 0.6739 |
| Macro Recall | 0.5618 |
| Macro F1 | 0.5975 |
| Micro F1 | 0.7365 |
| Weighted F1 | 0.7301 |
| Macro ROC-AUC | 0.9458 |
| Micro ROC-AUC | 0.9641 |
| Weighted ROC-AUC | 0.9327 |

Maximum absolute difference from saved Stage 9 test metrics: **0.000046** (all 12 metrics within saved 4-decimal rounding). Class-wise test highlights: Class_1 F1 0.6524 (P 0.7755 / R 0.5630); Class_2 F1 0.5057 (P 0.4400 / R 0.5946, only 37 positives, 1.96% prevalence); Class_3 F1 0.8008 (P 0.8407 / R 0.7646); Class_4 F1 0.4309 (P 0.6393 / R 0.3250).

### 5.2 Frozen quality categories on test (rules unchanged)

| Category | Test_Count | Test_Pct |
| --- | --- | --- |
| No predicted defects | 1027 | 54.454 |
| Low predicted defect burden | 806 | 42.736 |
| Moderate predicted defect burden | 53 | 2.81 |
| High predicted defect burden | 0 | 0 |

Reference burden tier agreement on test: exact tier match **0.7959**, within-one-tier **0.9894**, mean absolute tier difference **0.2147**, quadratic weighted kappa **0.6270**. Reference tiers are a proxy from true defect-label count (0/1/2/3+ labels), not industrial quality ground truth.

---

## 6. Validation Check Summary

| Category | Total | Passed | Failed |
| --- | --- | --- | --- |
| Boundary | 4 | 4 | 0 |
| CLI | 2 | 2 | 0 |
| Charts | 1 | 1 | 0 |
| Clustering | 2 | 2 | 0 |
| Consistency | 5 | 5 | 0 |
| Data | 5 | 5 | 0 |
| Inference | 2 | 2 | 0 |
| Model | 4 | 4 | 0 |
| Notebooks | 1 | 1 | 0 |
| Parity | 3 | 3 | 0 |
| Prediction CSV | 2 | 2 | 0 |

- **Total checks:** 31; **passed:** 31; **failed:** 0.
- Complete check-level log: `final_validation_summary.csv` (check ID, category, expected, observed, passed, details).
- Supporting evidence tables: `feature_parity_by_feature.csv`, `prediction_parity_summary.csv`, `preprocessing_parity_sample.csv`, `descriptive_clusters_test.csv`, `pipeline_test_predictions.csv`, `cli_smoke_predictions.csv`, `model_artifact_inventory.csv`, `notebook_verification.csv`.

---

## 7. Notebook-to-Pipeline Limitations and Mapping

| Stage | Notebook / asset | Pipeline implementation | Known limitation |
| --- | --- | --- | --- |
| Preprocessing | `Notebooks/03_image_preprocessing.ipynb` | `preprocess_image` (strict 1600×256×3 uint8 BGR → grayscale only) | Rejects other sizes/channel counts; no resizing or normalisation at inference |
| Feature extraction | `Notebooks/04_feature_extraction.ipynb` | Exact 15 functions + packaged SSIM reference asset (`fb4ad0679.jpg`) | CPU feature extraction is ~46 ms/image; no GPU/batch vectorisation |
| Classification | `Notebooks/08–09`, `Models/trained_models/random_forest_model.joblib` | `predict_features` using `predict`/`predict_proba` at threshold 0.5 | Existing model only; no retraining, calibration, or drift monitoring; Class_2 minority F1 0.5057 |
| Quality rules | `Notebooks/11_quality_assessment.ipynb` | `assess_quality_from_prediction` (QR1–QR4) | Prediction-based burden categories only; no official quality ground truth; zero High-burden test predictions |
| Clustering | `Notebooks/10_clustering.ipynb`, `Models/clustering/*` | `apply_descriptive_clustering` (separate output only) | Descriptive context only; not validated for quality improvement; not an input to final quality category |
| Benchmarks | `xgboost/knn/logistic_regression/svm_model.joblib` | Not loaded by inference pipeline | Remain Stage 8/9 comparison artifacts |

Additional limitations:
- Raw images must be available locally in `Dataset/train_images/` (gitignored data directory); precomputed-feature CSV mode allows inference without raw image re-extraction if the 15 features are already computed.
- Outputs are CSV files for academic analysis; no REST service, UI, database, Docker deployment, or edge/real-time plant integration is implemented or claimed.
- OpenCV single-thread determinism is required for exact parity with the saved feature table; different OpenCV versions could alter floating-point/edge results slightly.
- The packaged SSIM reference asset is validated by SHA-256 (`c535a74747387af8cd2cbf25e35d4873d525e6bf5627ea4708e2bc93b8ae01be`); replacing it would change `SSIM_to_Reference` and is not supported.

---

## 8. Usage

### 8.1 End-to-end from raw images (CLI)

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" Inference\inference_pipeline.py `
  --image-dir Dataset\train_images `
  --image-ids 005f02e20.jpg 00762aa3b.jpg `
  --output-csv Reports\final_integration\my_predictions.csv `
  --workers 8
```

Optional separate descriptive clustering output: add `--clusters-output-csv Reports\final_integration\my_descriptive_clusters.csv`.

### 8.2 Precomputed features (CLI)

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" Inference\inference_pipeline.py `
  --features-csv Prepared\test_dataset.csv `
  --output-csv Reports\final_integration\my_predictions.csv
```

### 8.3 Python API

```python
import sys
sys.path.insert(0, "Inference")
from inference_pipeline import load_pipeline

pipe = load_pipeline()  # project root auto-detected; artifacts loaded read-only
features, predictions = pipe.predict_images(
    ["Dataset/train_images/005f02e20.jpg"],
    image_ids=["005f02e20.jpg"],
)
print(predictions[["ImageId", "Quality_Assessment", "Assessment_Explanation"]])
```

---

## 9. Artifact Index for This Phase

| File | Purpose |
| --- | --- |
| `Reports/final_integration/final_integration_report.md` | This report |
| `Reports/final_integration/final_system_architecture.md` | Architecture, contracts, boundaries, component design |
| `Reports/final_integration/final_validation_summary.csv` | Per-check validation log (31 rows) |
| `Reports/final_integration/model_and_environment_summary.csv` | Environment, data, model, clustering artifact, rule, and pipeline summary (108 rows) |
| `Reports/final_integration/final_project_checklist.md` | Stage-by-stage project completion checklist |
| `Reports/final_integration/model_artifact_inventory.csv` | Wide model inventory for all 5 trained models |
| `Reports/final_integration/feature_parity_by_feature.csv` | Per-feature parity across 1,886 test images |
| `Reports/final_integration/prediction_parity_summary.csv` | Prediction/CSV parity checks |
| `Reports/final_integration/preprocessing_parity_sample.csv` | 64-image grayscale parity evidence |
| `Reports/final_integration/descriptive_clusters_test.csv` | Separate descriptive clustering output for test rows |
| `Reports/final_integration/pipeline_test_predictions.csv` | End-to-end pipeline test predictions (identical to canonical final predictions) |
| `Reports/final_integration/cli_smoke_predictions.csv` | 5-image CLI smoke test output |
| `Reports/final_integration/notebook_verification.csv` | Notebook cell/error/import scan |
| `Inference/inference_pipeline.py` | Reusable inference module + CLI |
| `Inference/assets/ssim_reference_fb4ad0679.png` | Frozen SSIM reference asset (SHA-256 verified) |
| `Inference/run_final_integration.py` | Reproducible integration validation runner |

**Conclusion:** The Phase 4 inference pipeline is integrated and verified end-to-end against the saved Stage 3/4 features and Stage 9/11 outputs, with all traditional-ML, feature-order, multi-label, read-only-model, and quality-rule constraints preserved.
