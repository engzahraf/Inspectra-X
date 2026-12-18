# Inspectra-X — Final System Architecture

**Date:** 2026-12-19  
**Project:** Inspectra-X — Traditional-ML-Based Automated Steel Surface Defect Classification and Quality Assessment System  
**Scope:** Final inference architecture, data contracts, artifact boundaries, and leakage controls.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    A["Raw image JPG<br/>1600 x 256 x 3, uint8"] --> B["Stage 3 Preprocessing<br/>BGR -> Grayscale only<br/>no filter / normalisation / resize"]
    B --> C["Stage 4 Feature Extraction<br/>15 approved handcrafted features"]
    R["Frozen SSIM reference asset<br/>fb4ad0679.jpg<br/>SHA-256 verified"] --> C
    C --> D["Saved Random Forest<br/>OneVsRestClassifier, 4 binary outputs<br/>threshold 0.5, read-only"]
    D --> E["Frozen Stage 11 Quality Rules<br/>QR1-QR4 from predicted class count"]
    E --> F["Final Prediction CSV<br/>ImageId + 4 predictions + 4 probabilities<br/>+ Quality_Assessment + Assessment_Explanation"]
    C -. "separate descriptive method" .-> G["Stage 10 Clustering<br/>StandardScaler -> KMeans K=2 -> PCA"]
    G -. "NOT used by rules" .-> E
    G --> H["Descriptive cluster output<br/>never included in final_predictions.csv"]
```

The production-style inference path is **A → B → C → D → E → F**. The clustering path **C → G → H** is optional, descriptive, and isolated from the quality decision.

---

## 2. Components and Responsibilities

| Component | Implementation | Inputs | Outputs | Artifacts | Status |
| --- | --- | --- | --- | --- | --- |
| Stage 3 preprocessing | `Inference/inference_pipeline.py: preprocess_image` | Raw BGR image, strict shape `(256,1600,3)`, dtype `uint8` | Single-channel grayscale `(256,1600)` `uint8` | None (stateless) | Integrated |
| Stage 4 feature extraction | `extract_all_features_from_gray` + 15 feature functions | Grayscale image + frozen SSIM reference | `ImageId` + 15 numeric features in approved order | `Inference/assets/ssim_reference_fb4ad0679.png` (SHA-256 `c535a74747387af8cd2cbf25e35d4873d525e6bf5627ea4708e2bc93b8ae01be`) | Integrated |
| Multi-label classifier | `InspectraInferencePipeline.predict_features` | Feature table with 15 columns | 4 binary predictions + 4 probabilities | `Models/trained_models/random_forest_model.joblib` (SHA-256 `e1abb63bc690f70d1ece44808960cb13838c96e9fe636ed5bd0f35855aa178db`) | Integrated |
| Frozen quality assessment | `assess_quality_from_prediction` | 4 binary predictions only (probabilities used in explanation text only) | Rule ID, quality category, explanation | Frozen QR definitions from Stage 11 | Integrated |
| Descriptive clustering | `InspectraInferencePipeline.apply_descriptive_clustering` | Feature table, scaler fitted on training data | `Descriptive_Cluster_ID`, `Descriptive_PC1`, `Descriptive_PC2` | `Models/clustering/clustering_scaler.joblib`, `kmeans_model.joblib`, `clustering_pca.joblib` | Separate only; NOT integrated into quality rules |
| Prediction CSV validator | `validate_prediction_frame` | Prediction DataFrame | Pass/fail integrity checks | None | Integrated |
| Phase 4 verification | `Inference/run_final_integration.py` | All artifacts/data | Evidence CSVs + Markdown reports | `Reports/final_integration/*` | Verification harness |

**Traditional ML only:** scikit-learn (Random Forest, StandardScaler, KMeans, PCA), OpenCV, scikit-image, NumPy, pandas. No CNN, U-Net, ANN, RNN, LSTM, Transformer, or deep-learning framework is imported or used.

---

## 3. Data Contracts

### 3.1 Approved 15-feature vector (exact order)

| # | Feature | Category |
| ---: | --- | --- |
| 1 | `GLCM_Contrast` | Texture |
| 2 | `GLCM_Correlation` | Texture |
| 3 | `GLCM_Energy` | Texture |
| 4 | `LBP_Histogram_Entropy` | Texture |
| 5 | `Gabor_Response_Energy` | Texture |
| 6 | `Canny_Edge_Density` | Edge |
| 7 | `Sobel_Edge_Magnitude_Mean` | Edge |
| 8 | `Laplacian_Edge_Variance` | Edge |
| 9 | `Connected_Component_Count` | Morphological |
| 10 | `Largest_Component_Solidity` | Morphological |
| 11 | `Defect_Aspect_Ratio` | Morphological |
| 12 | `Skeleton_Branching_Complexity` | Morphological |
| 13 | `Image_Entropy` | Statistical/Spectral |
| 14 | `SSIM_to_Reference` | Statistical/Spectral |
| 15 | `Fourier_Peak_Frequency` | Statistical/Spectral |

Order is enforced by:
- `FEATURE_COLUMNS` constant in `Inference/inference_pipeline.py`;
- `model.feature_names_in_` check on the saved Random Forest;
- `clustering_scaler.feature_names_in_` check for the optional clustering component;
- feature-parity verification against the saved Stage 4 test features on all 1,886 test images (max abs diff `7.276e-12`).

### 3.2 Model input/output contract

- Input: DataFrame with 15 approved feature columns (extra columns such as targets are ignored by selection of the approved feature names) or NumPy array `(n, 15)` plus explicit `image_ids`.
- Classifier: `OneVsRestClassifier` of 4 `RandomForestClassifier` estimators (`n_estimators=200, max_depth=18, min_samples_leaf=2, class_weight='balanced', random_state=42`) with `n_features_in_=15`, `multilabel_=True`, `classes_=[0,1,2,3]`.
- Outputs: `predict()` shape `(n,4)` binary, `predict_proba()` shape `(n,4)` in `[0,1]`. Verified `predict() == (predict_proba() >= 0.5)` exactly on all splits.
- Threshold: **0.5**, unchanged from Stages 8–9; no threshold tuning was performed.

### 3.3 Final prediction CSV schema

`Reports/quality_assessment/final_predictions.csv` is the canonical held-out test prediction file (1,886 rows × 11 columns):

| Column | Meaning |
| --- | --- |
| `ImageId` | Test image filename (unique, `1,886` rows) |
| `Class_1_Prediction` … `Class_4_Prediction` | Four independent binary outputs `(0, 1)` |
| `Class_1_Probability` … `Class_4_Probability` | Random Forest one-vs-rest probabilities in `[0, 1]` |
| `Quality_Assessment` | Frozen prediction-based burden category (QR1–QR4) |
| `Assessment_Explanation` | Human-readable rule, predicted positives with probabilities, disclaimer |

`Cluster_ID` and `Descriptive_Cluster_ID` are **not** present in final prediction files.

### 3.4 Frozen quality rules

| Rule | Predicted defect-class count | Category | Inputs |
| --- | --- | --- | --- |
| `QR1` | `k = 0` | `No predicted defects` | 4 binary predictions only |
| `QR2` | `k = 1` | `Low predicted defect burden` | 4 binary predictions only |
| `QR3` | `k = 2` | `Moderate predicted defect burden` | 4 binary predictions only |
| `QR4` | `k >= 3` | `High predicted defect burden` | 4 binary predictions only |

Rules never use ground-truth labels, cluster IDs, metadata, or probability magnitudes as decision inputs. Probabilities appear only inside `Assessment_Explanation`. Categories are prediction-based defect-burden descriptors, **not** official industrial quality grades, defect severity, or certified inspection outcomes.

---

## 4. Read-Only Artifacts and Integrity Boundaries

| Artifact class | Paths | Loading policy |
| --- | --- | --- |
| Primary classifier | `Models/trained_models/random_forest_model.joblib` | Read-only; SHA-256 checked before/after integration (`e1abb63bc690f70d1ece44808960cb13838c96e9fe636ed5bd0f35855aa178db`) |
| Benchmark classifiers | `Models/trained_models/xgboost_model.joblib`, `knn_model.joblib`, `logistic_regression_model.joblib`, `svm_model.joblib` | Loaded read-only for verification only; not used by final inference |
| Clustering artifacts | `Models/clustering/clustering_scaler.joblib`, `kmeans_model.joblib`, `clustering_pca.joblib`, `clustering_metadata.json` | Read-only; optional descriptive method only |
| Frozen SSIM reference asset | `Inference/assets/ssim_reference_fb4ad0679.png` | Packaged byte-identical copy of Stage 4 reference; SHA-256 validated at load |
| Datasets | `Prepared/train_dataset.csv`, `validation_dataset.csv`, `test_dataset.csv`, `steel_defect_ml_dataset.csv` | Read-only inputs; never overwritten by integration |
| Stage 10/11 outputs | `Reports/clustering/*`, `Reports/quality_assessment/*` | Read-only prior deliverables; verified unchanged |

The inference module performs no `.fit(`, no model saving, and no dataset modification. Protected SHA-256 verification passed for **30/30** artifacts and notebooks.

---

## 5. Leakage Prevention and Evaluation Protocol

1. **Feature isolation:** all 15 features are computed from image content only. The SSIM reference image is a label-free image selected in Stage 4 by unsupervised intensity criteria (`fb4ad0679.jpg`, confirmed absent from cleaned defect annotations). `ClassId`/`EncodedPixels` are never inputs to feature calculations.
2. **Split protocol:** `MultilabelStratifiedShuffleSplit` with `random_state=42` produced train 8,797 / validation 1,885 / test 1,886 with zero ImageId overlap and preserved multi-label ratios.
3. **Training-only fitting:** model scalers (inside KNN/Logistic/SVM pipelines), clustering `StandardScaler`, KMeans, and PCA were fitted on training data only. Validation/test are transformed/predicted without refitting.
4. **Quality rule development:** QR1–QR4 depend only on predicted class count at threshold 0.5; they were frozen (`RULES_FROZEN = True`) before any test evaluation. Validation was used to reject K-Means context; test was evaluated once on the frozen approach.
5. **Test-label use:** test labels are used only for final evaluation and post-hoc verification, never for tuning, threshold selection, feature selection, or quality-rule design.
6. **Inference-time isolation:** the pipeline reads only image pixels / feature columns and frozen artifacts; it never reads target labels for prediction or quality categorization.

---

## 6. Clustering Component Design and Exclusion Rationale

- Stage 10 selected K-Means `K=2` (`init='k-means++', n_init=10, max_iter=300, random_state=42`), fitted on training-only standardised features: training silhouette **0.3545**, validation silhouette **0.3549**, Davies-Bouldin **1.0993**, Calinski-Harabasz **2,892.00**, cluster sizes train `1,306 / 7,491`.
- PCA (2 components, training-only fit) explains **38.14% + 19.95% = 58.09%** variance; used for visualization only.
- Stage 11 validation-only evaluation of K-Means context modifiers against an explicit reference burden tier (derived from true defect-label count; proxy only) showed:
  - RF-only exact tier match **0.8069**, within-one **0.9889**, mean abs tier diff **0.2042**;
  - `RF + KM-A` **0.7188**; `RF + KM-B` **0.6854**; `RF + KM-C` **0.8021**.
- Association diagnostics on validation: bias-corrected Cramér's V for cluster vs reference tier **0.1283**, cluster vs predicted tier **0.1763**, RF predicted tier vs reference **0.5082**, RF+cluster crossed tier vs reference **0.5091** (negligible added information).
- Decision: clustering is **not integrated**. Cluster labels are arbitrary group IDs, not defect classes, severity grades, or quality labels.

---

## 7. Notebook-to-Pipeline Mapping and Limitations

| Research artifact | Pipeline implementation | Fidelity / limitation |
| --- | --- | --- |
| `Notebooks/03_image_preprocessing.ipynb` (`preprocess_image`) | `preprocess_image` in `Inference/inference_pipeline.py` | Exact same strict validation and `cv2.cvtColor(BGR2GRAY)`; rejects non-1600×256×3 images; no filtering/normalisation |
| `Notebooks/04_feature_extraction.ipynb` (15 feature functions, reference) | Exact function logic + packaged reference asset + single-threaded OpenCV context | Feature parity max abs diff `7.276e-12` over 1,886 test images; CPU-bound extraction; requires reference asset to remain unchanged |
| `Notebooks/08–09` Random Forest artifact | Read-only `joblib.load`; `predict` / `predict_proba` at 0.5 | Existing model only; probabilities are not calibrated; Class_2 minority performance is weak (test F1 0.5057) |
| `Notebooks/10_clustering.ipynb` | Separate `apply_descriptive_clustering` using scaler + KMeans + PCA | Descriptive only; no native predict needed beyond KMeans; not used by quality rules and not included in final CSV |
| `Notebooks/11_quality_assessment.ipynb` | `assess_quality_from_prediction` with identical explanation format | Prediction-based burden categories; no ground-truth industrial quality standard exists |

Pipeline-level operational limitations:
- No serving API, web UI, containerisation, streaming, GPU acceleration, database, or plant-system integration is implemented or claimed; this is a reproducible local CPU pipeline and CSV/CLI/Python interface.
- Inputs must exist as local files (raw images) or a feature table with the exact 15 columns; missing/corrupt images raise errors (no silent fallback).
- Feature extraction depends on OpenCV/scikit-image versions and single-thread OpenCV mode for exact parity with saved features.
- Probability outputs and `Assessment_Explanation` should be interpreted with Class_2 imbalance and label correlation caveats; not suitable as certified industrial acceptance decisions without domain validation.

---

## 8. Verification Status

- Final validation checks: **31/31 passed** (`Reports/final_integration/final_validation_summary.csv`).
- End-to-end raw-image inference: **1,886/1,886** test images completed in **86.97 s** (8 workers).
- Prediction parity: 0 binary mismatches, probability max diff `4.441e-16`, 0 category mismatches, 0 explanation mismatches.
- Protected artifacts unchanged; no tracked file modifications; no commits/pushes.
