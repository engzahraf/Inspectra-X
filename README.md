# Inspectra-X — Traditional-ML Steel Surface Defect Classification and Quality Assessment

**Project:** Inspectra-X — ML-Based Automated Steel Surface Defect Classification and Quality Assessment System  
**Approach:** Traditional machine learning only — **no CNN, U-Net, ANN, RNN, LSTM, Transformer, deep learning, or neural network**  
**Dataset:** Kaggle Severstal Steel Defect Detection — `12,568` steel strip images (`1600 × 256` JPEG)  
**Status:** Stages 1–11 and Phase 4 final integration complete and verified on disk (uncommitted worktree deliverables; no commit or push was made)

> **Important scope note:** Inspectra-X is an academic traditional-ML project. Its quality categories are transparent, prediction-based **defect-burden descriptors**, not official industrial quality grades, defect severity scores, or certified inspection outcomes. No industrial quality ground truth exists in the dataset.

---

## 1. Project Overview

Inspectra-X is an end-to-end, reproducible traditional machine-learning pipeline for steel surface defect analysis:

1. **Data cleaning** of the raw Severstal annotation CSV without altering original files.
2. **Image preprocessing** — lossless conversion of all `12,568` raw images to 8-bit grayscale PNGs (no filtering, normalization, or resizing).
3. **Handcrafted feature extraction** — exactly `15` interpretable image-derived features in a frozen order.
4. **Dataset preparation** — leak-free multi-label stratified split into train / validation / test.
5. **Exploratory data analysis and feature-selection analysis** using training data only.
6. **Multi-label model training** — five traditional one-vs-rest classifiers (Random Forest, XGBoost, KNN, Logistic Regression, SVM).
7. **Model evaluation** — validation and held-out test evaluation with multi-label metrics, class-wise analysis, and confusion matrices.
8. **Unsupervised descriptive clustering** — training-only StandardScaler + K-Means (`K = 2`) + 2D PCA visualization.
9. **Quality assessment** — existing Random Forest loaded read-only, four binary outputs at the unchanged `0.5` threshold, and frozen count-based quality rules `QR1–QR4`.
10. **Phase 4 final integration** — reusable inference module `Inference/inference_pipeline.py`, end-to-end verification on all `1,886` test raw images, and final reports under `Reports/final_integration/`.

---

## 2. Problem Statement

Steel strip surface images can contain multiple defect types on the same image, many images are defect-free, and defect classes are strongly imbalanced (for example, `Class_2` has only `37` positive images in the test split, `1.96%` prevalence). A practical academic system must therefore:

- classify **four independent binary defect labels jointly** per image (multi-label classification), without collapsing the task to single-label classification;
- use only image-derived, label-free handcrafted features for prediction, avoiding ground-truth annotation leakage;
- keep every model and feature decision auditable and reproducible under traditional ML;
- provide a transparent, non-fabricated assessment layer without inventing a quality ground truth that does not exist in the dataset;
- preserve all existing trained models, notebooks, datasets, scalers, and artifacts while adding the remaining stages and a reusable inference pipeline.

---

## 3. Objectives

- Complete all project stages in order through final integration: data cleaning → preprocessing → feature extraction → dataset preparation → EDA → feature selection → model training → model evaluation → unsupervised clustering → quality assessment → Phase 4 integration.
- Preserve exactly the `15` approved handcrafted features and their fixed order everywhere.
- Preserve the multi-label (`OneVsRestClassifier`) structure of all five trained models; do not retrain or overwrite existing artifacts.
- Fit all scalers, PCA, and K-Means on training data only; never use target labels for clustering fitting/selection or quality-rule inputs.
- Freeze quality-assessment rules before test evaluation; evaluate the held-out test split once and avoid test-based tuning.
- Integrate K-Means context only if it adds useful independent information. Otherwise retain Random Forest-only quality assessment and keep clustering descriptive and separate.
- Verify every generated notebook, artifact, CSV, chart, and report on disk, including end-to-end inference from raw test images.
- Create clear documentation with actual verified results and explicit limitations.

---

## 4. Key Features

- **Exactly 15 approved handcrafted features** in fixed order across features CSV, prepared datasets, scaler `feature_names_in_`, all five models, and the inference pipeline.
- **Multi-label classification preserved:** `OneVsRestClassifier` with four independent binary estimators (`classes_ = [0, 1, 2, 3]`), outputs shape `(n, 4)`.
- **Five traditional ML models:** Random Forest, XGBoost, KNN, Logistic Regression, SVM.
- **Existing Random Forest reused read-only** (`Models/trained_models/random_forest_model.joblib`) for quality assessment and final inference.
- **Leak-free feature extraction:** all features computed from preprocessed grayscale image content only; SSIM reference and morphological candidate regions are label-free. `ClassId`/`EncodedPixels` never enter feature calculations.
- **Leak-free splitting:** `MultilabelStratifiedShuffleSplit` (`random_state=42`), `0` overlap across `8,797 / 1,885 / 1,886` images.
- **Frozen rule-based quality categories:** `QR1–QR4` depend only on the number of positive Random Forest binary predictions at threshold `0.5`.
- **Descriptive clustering kept separate:** K-Means `K = 2` artifacts are exposed only through an optional descriptive method and are not inputs to quality rules.
- **Reusable inference:** Python API and CLI accepting either raw image paths or a precomputed-feature CSV; packaged frozen SSIM reference asset with SHA-256 validation.
- **Reproducible verification evidence:** `31/31` Phase 4 validation checks passed; `30/30` protected artifacts unchanged by SHA-256.

---

## 5. Dataset

**Source:** Kaggle Severstal Steel Defect Detection (`Dataset/train.csv`, `Dataset/train_images/`). The raw data directory is local and gitignored.

- **Images:** `12,568` JPEG images, uniformly `1600 × 256 × 3` (`uint8`), all readable.
- **Raw annotation CSV:** `7,095` rows × `3` columns (`ImageId`, `ClassId`, `EncodedPixels`); all annotation rows passed validation.
- **Annotated defective images:** `6,666` unique `ImageId`s in the annotation CSV.
- **Defect-free images:** `5,902` image files present on disk but absent from the label CSV (the documented Severstal defect-free representation).
- **Multi-label structure:** `6,239` single-label defective images and `427` images with two or more defect classes (`6,239 + 427 + 5,902 = 12,568`).
- **Defect class label counts (annotation rows):**

| Class | Positive label rows | Share of 12,568 images | Description |
|---|---:|---:|---|
| `Class_1` | 897 | 7.14% | Defect class 1 |
| `Class_2` | 247 | 1.97% | Defect class 2 (severely imbalanced minority class) |
| `Class_3` | 5,150 | 40.98% | Defect class 3 (most frequent class) |
| `Class_4` | 801 | 6.37% | Defect class 4 |
| **Total label rows** | **7,095** | **—** | Four binary targets, not mutually exclusive; multi-label images contribute once per present class |

**Prepared splits** (`Prepared/train_dataset.csv`, `Prepared/validation_dataset.csv`, `Prepared/test_dataset.csv`):

| Split | Images | `Class_1` positives | `Class_2` positives | `Class_3` positives | `Class_4` positives | Defect-free images | Multi-label images (≥2 classes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train (70.00%) | 8,797 | 628 | 173 | 3,605 | 561 | 4,124 | 292 |
| Validation (15.00%) | 1,885 | 134 | 37 | 772 | 120 | 887 | 65 |
| Test (15.01%) | 1,886 | 135 | 37 | 773 | 120 | 891 | 70 |
| **Total** | **12,568** | **897** | **247** | **5,150** | **801** | **5,902** | **427** |

---

## 6. Tech Stack

- **Language:** Python `3.10.11`
- **Traditional ML and numerical stack:**

| Package | Version | Role |
|---|---|---|
| `numpy` | 2.2.6 | Numerical arrays |
| `pandas` | 2.3.3 | CSV / tabular processing |
| `scikit-learn` | 1.7.2 | `OneVsRestClassifier`, Random Forest, KNN, Logistic Regression, SVM, StandardScaler, KMeans, PCA, metrics |
| `xgboost` | 3.2.0 | XGBoost benchmark model |
| `joblib` | 1.6.0 | Model serialization / read-only loading |
| `opencv-python` (`cv2`) | 5.0.0 | Image I/O, grayscale conversion, filters, Canny/Sobel/Laplacian, morphology |
| `scikit-image` | 0.25.2 | GLCM, LBP, hysteresis thresholding, skeletonization, convex hull |
| `matplotlib` | 3.10.9 | Report visualizations |
| `Pillow` | 12.3.0 | Image I/O validation |
| `scipy` | 1.15.3 | Scientific dependency |
| `tqdm`, `nbconvert`, Jupyter | installed locally | Notebook progress and execution |

- **Hard constraint:** no Torch, TensorFlow, Keras, JAX, Transformers, or other deep-learning/neural-network libraries are imported or used. Automated scans found **0 deep-learning imports** in all notebook code cells and `Inference/*.py`.

---

## 7. Repository Structure

```text
Inspectra-X/
├── README.md                              # This file
├── .gitignore
├── Dataset/                               # Local raw Severstal data (gitignored)
│   ├── train.csv                          # Raw annotations (7,095 rows)
│   └── train_images/                      # 12,568 raw JPEG images (1600×256)
├── Cleaned/
│   └── train_cleaned.csv                  # Validated cleaned annotations (7,095 rows)
├── Processed/
│   └── preprocessed_images/               # 12,568 lossless grayscale PNGs (gitignored local outputs)
├── Features/
│   └── steel_defect_features.csv          # 12,568 × 16: ImageId + 15 features
├── Prepared/
│   ├── steel_defect_ml_dataset.csv        # 12,568 × 20
│   ├── train_dataset.csv                  # 8,797 × 20
│   ├── validation_dataset.csv             # 1,885 × 20
│   └── test_dataset.csv                   # 1,886 × 20
├── Models/
│   ├── trained_models/
│   │   ├── random_forest_model.joblib     # Primary multi-label classifier (read-only)
│   │   ├── xgboost_model.joblib
│   │   ├── knn_model.joblib
│   │   ├── logistic_regression_model.joblib
│   │   └── svm_model.joblib
│   └── clustering/
│       ├── clustering_scaler.joblib       # StandardScaler fitted on training only
│       ├── kmeans_model.joblib            # KMeans, K=2
│       ├── clustering_pca.joblib          # 2-component PCA fitted on training only
│       └── clustering_metadata.json
├── Notebooks/
│   ├── 02_data_cleaning.ipynb
│   ├── 03_image_preprocessing.ipynb
│   ├── 04_feature_extraction.ipynb
│   ├── 05_dataset_preparation.ipynb
│   ├── 06_exploratory_data_analysis.ipynb
│   ├── 07_feature_selection.ipynb
│   ├── 08_model_training.ipynb
│   ├── 09_model_evaluation.ipynb
│   ├── 10_clustering.ipynb
│   └── 11_quality_assessment.ipynb
├── Inference/
│   ├── inference_pipeline.py              # Reusable traditional-ML inference module + CLI
│   ├── run_final_integration.py           # Reproducible Phase 4 verification runner
│   └── assets/
│       └── ssim_reference_fb4ad0679.png   # Frozen SSIM reference asset (byte-identical to Stage 4 reference)
└── Reports/
    ├── cleaning/                          # Cleaning CSV reports
    ├── preprocessing/                     # Preprocessing summary and validation reports
    ├── feature_extraction/                # Feature summary, statistics, validation report
    ├── dataset_preparation/               # Dataset/split/class distribution reports
    ├── eda/                               # Training-only EDA tables and charts
    ├── feature_selection/                 # MI/RF feature ranking and comparison chart
    ├── model_training/                    # Training/validation results and configuration
    ├── model_evaluation/                  # Validation/test metrics, class-wise metrics, charts, confusion matrices
    ├── clustering/                        # Stage 10 tables, report, and 4 charts
    ├── quality_assessment/                # Stage 11 predictions, reports, tables, and 4 charts
    ├── final_integration/                 # Phase 4 architecture, reports, validation summary, evidence CSVs
    └── project_readiness_report.md
```

---

## 8. End-to-End Architecture

```mermaid
flowchart LR
    A["Raw JPG image<br/>1600×256×3, uint8"] --> B["Preprocessing<br/>BGR → grayscale only"]
    B --> C["Feature Extraction<br/>15 approved handcrafted features"]
    R["Frozen SSIM reference asset<br/>fb4ad0679.jpg<br/>SHA-256 verified"] --> C
    C --> D["Saved Random Forest<br/>OneVsRestClassifier, 4 binary outputs<br/>threshold 0.5, loaded read-only"]
    D --> E["Frozen quality rules QR1–QR4<br/>based on predicted positive count k"]
    E --> F["Final prediction CSV<br/>ImageId + 4 predictions + 4 probabilities<br/>+ Quality_Assessment + Assessment_Explanation"]
    C -. "optional descriptive method only" .-> G["Descriptive clustering<br/>StandardScaler → KMeans K=2 → PCA"]
    G -. "never used by rules" .-> E
    G --> H["Separate descriptive cluster output<br/>Descriptive_Cluster_ID, Descriptive_PC1, Descriptive_PC2"]
```

- **Primary inference path:** raw image → preprocessing (`Inference/inference_pipeline.py: preprocess_image`) → 15 features (`extract_all_features_from_gray`) → `random_forest_model.joblib` `predict`/`predict_proba` at threshold `0.5` → frozen quality rules → 11-column prediction CSV.
- **Clustering path:** optional `apply_descriptive_clustering(features)` producing descriptive columns only; it is **not** an input to any quality rule and never appears in `final_predictions.csv`.
- **Label leakage controls:** all features are image-content only; scalers/PCA/K-Means fit on training data only; quality rules were frozen before test evaluation; test labels are used only for evaluation, never for tuning.
- **Read-only artifacts:** the inference module contains `0` `.fit(` calls and `0` `joblib.dump` calls.

---

## 9. Data Cleaning

**Notebook:** `Notebooks/02_data_cleaning.ipynb` · **Outputs:** `Cleaned/train_cleaned.csv`, `Reports/cleaning/`

- Loaded raw annotation CSV (`7,095` rows × `3` columns: `ImageId`, `ClassId`, `EncodedPixels`) and inspected `Dataset/train_images/` (all `12,568` files).
- Reconciled annotation coverage: `6,666` unique annotated defective images; `5,902` valid defect-free images present on disk without CSV rows.
- Missing/blank check: `0` invalid missing values in `ImageId`/`ClassId`; `0` NaN `EncodedPixels` rows in this compact CSV format (defect-free images are represented by absence from the CSV, not by NaN rows); `0` genuinely invalid records removed.
- Duplicate check: `0` exact duplicate rows; `0` duplicate `(ImageId, ClassId)` pairs; `427` multi-label images preserved.
- Image validation: `0` missing, corrupted, or unreadable images; `0` images with unexpected dimensions/channels.
- RLE validation: all `7,095` `EncodedPixels` strings valid (format, parity, range, overlap checks); `0` invalid RLE annotations.
- Saved `Cleaned/train_cleaned.csv` with `7,095` rows; original `Dataset/train.csv` kept unchanged (SHA-256 `653e98583cdcacc71c74924e40baa6edd24b3710581742c1ddfddc0037c41c4e`).
- Notebook 02 has `0` error outputs (it contains one empty code cell with no source/outputs).

---

## 10. Image Preprocessing

**Notebook:** `Notebooks/03_image_preprocessing.ipynb` · **Outputs:** `Processed/preprocessed_images/*.png`, `Reports/preprocessing/`

- All `12,568` original images validated as readable, `1600 × 256`, `3` channels, `uint8`.
- All images had identical R, G, B channels (`ChannelMaxDiff = 0`); therefore `cv2.cvtColor(BGR, cv2.COLOR_BGR2GRAY)` is lossless.
- **Final pipeline:** strict read validation → grayscale conversion only. **No** Gaussian/median filtering, intensity normalization, resizing, or cropping applied.
- Rationale evidence: median estimated noise sigma `2.869` gray levels (low noise); Gaussian/median filtering reduced noise but attenuated fine defect edges/texture; per-image normalization amplified noise and changed intensities.
- Saved `12,568` lossless single-channel 8-bit PNGs (`2,963.24 MB`) with the same filename stems (`<stem>.jpg` → `<stem>.png`); original JPEG images untouched.
- Validation: `12,568/12,568` processed, `0` failures, `12,568/12,568` reloaded PNGs pixel-exact with source grayscale. Processing time: `277.4 s` (`4.62` minutes).

---

## 11. Feature Extraction

**Notebook:** `Notebooks/04_feature_extraction.ipynb` · **Outputs:** `Features/steel_defect_features.csv`, `Reports/feature_extraction/`

Exactly **15 approved handcrafted features** are computed per image, in this fixed order:

| # | Feature | Category |
|---:|---|---|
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

- **Feature table:** `12,568` rows × `16` columns (`ImageId` + `15` features); one row per preprocessed image, including all `5,902` defect-free images.
- **Leakage control:** every feature is computed from grayscale image pixels only. Morphological features use a label-free image-based Gaussian-residual hysteresis segmentation candidate region, never `EncodedPixels` or `ClassId`.
- **Frozen SSIM reference:** `fb4ad0679.jpg` (processed: `Processed/preprocessed_images/fb4ad0679.png`), selected by unsupervised label-free criteria and confirmed absent from cleaned defect annotations; self-SSIM = `1.000000`.
- **Quality checks:** `0` failed extractions, `0` missing values, `0` infinite values, `0` duplicate `ImageId`s; `3` images had no candidate morphological component and used documented finite fallbacks (`no_candidate_component=3`).
- **Runtime:** `521.8 s` (`8.70` minutes) with `8` worker threads (`41.52 ms/image` effective).
- **Validation:** `21/21` checks passed. The function implementations and single-threaded OpenCV extraction behavior are reproduced in `Inference/inference_pipeline.py`.

---

## 12. Dataset Preparation & EDA

**Notebooks:** `Notebooks/05_dataset_preparation.ipynb`, `Notebooks/06_exploratory_data_analysis.ipynb` · **Outputs:** `Prepared/*.csv`, `Reports/dataset_preparation/`, `Reports/eda/`

### Dataset preparation

- Joined image features with cleaned annotations into binary targets `Class_1`, `Class_2`, `Class_3`, `Class_4`; defect-free images receive `[0, 0, 0, 0]`.
- Prepared schema: `ImageId` + `15` features + `4` targets = `20` columns; `12,568` rows total.
- Split via `MultilabelStratifiedShuffleSplit` (`random_state=42`): train `8,797`, validation `1,885`, test `1,886`; `0` `ImageId` overlap; multi-label ratios and per-class positives preserved across splits (see Dataset section).
- Validation: `13/13` dataset preparation checks passed; all four prepared files have finite numeric features and binary targets.
- Outputs: `Prepared/steel_defect_ml_dataset.csv`, `Prepared/train_dataset.csv`, `Prepared/validation_dataset.csv`, `Prepared/test_dataset.csv`.

### Exploratory data analysis (training split only)

- Scope: `8,797` training images × `15` features + `4` targets; `0` missing/infinite values, `0` duplicate `ImageId`s.
- Training label distribution: `4,124` defect-free images, `4,381` single-label images, `292` multi-label images.
- Correlation analysis: `10` feature pairs with `|r| ≥ 0.70`; strongest pair `GLCM_Contrast` vs `Gabor_Response_Energy` (`r = 0.9833`).
- Outliers retained intentionally; top IQR-outlier feature `GLCM_Energy` (`1,281` flagged values, `14.56%`).
- Outputs include `Reports/eda/eda_summary.csv`, `feature_correlation.csv`, `descriptive_statistics.csv`, `outlier_analysis.csv`, and charts for class distributions, feature distributions/boxplots, correlation heatmap, and class-wise feature comparisons.

---

## 13. Feature Selection

**Notebook:** `Notebooks/07_feature_selection.ipynb` · **Outputs:** `Reports/feature_selection/`

- Analysis used **training data only** (`8,797` images) and `0` test data.
- Combined mutual-information (MI) and Random-Forest-based importance ranking across the `4` target classes; top combined feature: `LBP_Histogram_Entropy`.
- Analysis outcome: `12` features marked selected, `3` marked excluded for redundancy / low importance:
  - `GLCM_Contrast` — highly redundant with stronger predictor `Gabor_Response_Energy` (`|r| = 0.9833`);
  - `Laplacian_Edge_Variance` — low importance and redundant with `GLCM_Contrast` (`|r| = 0.9342`);
  - `Largest_Component_Solidity` — lowest overall importance across MI and RF with no class-specific spike.
- **Important implementation fact:** this analysis did **not** drop columns from the approved datasets or retrain models. All five existing models were trained on all `15` approved features (`n_features_in_ = 15`), and all prepared splits retain all `15` features. No existing model was altered.

---

## 14. Model Training

**Notebook:** `Notebooks/08_model_training.ipynb` · **Outputs:** `Models/trained_models/*.joblib`, `Reports/model_training/`

All five models are traditional multi-label `OneVsRestClassifier` wrappers with `4` independent binary estimators (`classes_ = [0, 1, 2, 3]`, `multilabel_ = True`), trained on `8,797` training rows and validated on `1,885` validation rows:

| Model artifact | Algorithm | Configuration | Scaler inside model | Train time (s) |
|---|---|---|---|---:|
| `random_forest_model.joblib` | Random Forest Classifier | `n_estimators=200, max_depth=18, min_samples_leaf=2, class_weight='balanced', random_state=42` | No | 2.774 |
| `xgboost_model.joblib` | XGBoost Classifier | `n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42` | No | 0.873 |
| `knn_model.joblib` | K-Nearest Neighbors (KNN) | `KNeighborsClassifier(n_neighbors=5, weights='distance')` | Yes (`StandardScaler` fitted on training only) | 0.086 |
| `logistic_regression_model.joblib` | Logistic Regression | `LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42)` | Yes (`StandardScaler` fitted on training only) | 0.146 |
| `svm_model.joblib` | Support Vector Machine (SVM) | `SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True, random_state=42)` | Yes (`StandardScaler` fitted on training only) | 27.348 |

**Training / validation results:**

| Model | Train Macro-F1 | Train Micro-F1 | Val Macro-F1 | Val Micro-F1 | Val Weighted-F1 | Val Subset Accuracy | Val Hamming Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9574 | 0.9811 | 0.5978 | 0.7428 | 0.7377 | 0.7740 | 0.0678 |
| XGBoost | 0.8603 | 0.8595 | 0.6173 | 0.7367 | 0.7259 | 0.7777 | 0.0675 |
| KNN | 1.0000 | 1.0000 | 0.5243 | 0.6864 | 0.6749 | 0.7369 | 0.0816 |
| Logistic Regression | 0.3553 | 0.4602 | 0.3582 | 0.4643 | 0.5817 | 0.3135 | 0.2525 |
| SVM | 0.5039 | 0.6287 | 0.4856 | 0.6245 | 0.6994 | 0.5411 | 0.1424 |

- All five `.joblib` artifacts reload under active Python `3.10.11` / scikit-learn `1.7.2` with **0 deserialization warnings**, exact `15`-feature order, and `4` binary estimators each.
- Models were serialized and reload-verified in Notebook 08; Phase 4 verified all five again read-only after integration (`30/30` protected hashes unchanged).

---

## 15. Model Evaluation

**Notebook:** `Notebooks/09_model_evaluation.ipynb` · **Outputs:** `Reports/model_evaluation/`

Evaluation followed validation-first development, then a single held-out test evaluation (`1,886` test images; test labels never used for training or tuning).

### Held-out test metrics (all five models)

| Model | Subset Accuracy | Hamming Loss | Macro-F1 | Micro-F1 | Weighted-F1 | Macro ROC-AUC | Micro ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.7667** | **0.0691** | **0.5975** | **0.7365** | **0.7301** | **0.9458** | **0.9641** |
| XGBoost | 0.7683 | 0.0684 | 0.5898 | 0.7267 | 0.7119 | 0.9415 | 0.9607 |
| KNN | 0.7259 | 0.0830 | 0.5054 | 0.6826 | 0.6689 | 0.8516 | 0.9101 |
| Logistic Regression | 0.3107 | 0.2549 | 0.3572 | 0.4588 | 0.5760 | 0.8418 | 0.8200 |
| SVM | 0.5419 | 0.1466 | 0.4835 | 0.6072 | 0.6751 | 0.9241 | 0.9492 |

- Random Forest ranked first among the five models on held-out test **Macro-F1** (`0.5975`) and **Micro-F1** (`0.7365`); validation had XGBoost higher on Macro-F1 (`0.6173` vs `0.5978`) while Random Forest had higher validation Micro-F1 (`0.7428` vs `0.7367`).
- **Random Forest class-wise test performance:**

| Class | Precision | Recall | F1 | Test positives / prevalence | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `Class_1` | 0.7755 | 0.5630 | 0.6524 | 135 / 7.16% | 0.9598 |
| `Class_2` | 0.4400 | 0.5946 | 0.5057 | 37 / 1.96% | 0.9801 |
| `Class_3` | 0.8407 | 0.7646 | 0.8008 | 773 / 40.99% | 0.9284 |
| `Class_4` | 0.6393 | 0.3250 | 0.4309 | 120 / 6.36% | 0.9149 |

- Existing `random_forest_model.joblib` was retained read-only for Stages 11 and Phase 4 as the designated primary multi-label classifier; no retraining, hyperparameter change, or threshold tuning was performed. Threshold stayed at `0.5` and `predict()` was verified to equal `(predict_proba() >= 0.5)`.
- Reports include validation/test comparison CSVs/charts and binary confusion matrices for every model and class under `Reports/model_evaluation/confusion_matrices/` and `Reports/model_evaluation/test_confusion_matrices/`.
- **Limitations visible in results:** `Class_2` is extremely imbalanced (`37` positives in test) and its F1 is `0.5057`; `Class_4` recall is `0.3250`.

---

## 16. Unsupervised Clustering

**Notebook:** `Notebooks/10_clustering.ipynb` (57 cells, 0 errors) · **Outputs:** `Models/clustering/`, `Reports/clustering/`

- **Inputs:** the `15` approved features only; `StandardScaler` fitted on training data only (`8,797` rows), then applied without refitting to validation (`1,885`) and test (`1,886`).
- **Algorithm choice:** K-Means over `K = 2…10` using training inertia and unsupervised silhouette metrics with a pre-declared selection protocol; validation used only for out-of-sample stability; target labels never entered fitting, selection, or algorithm choice.
- **Selected model:** K-Means `K = 2` (`init='k-means++'`, `n_init=10`, `max_iter=300`, `random_state=42`).

| Metric | Train | Validation |
|---|---:|---:|
| Silhouette score | 0.3545 | 0.3549 |
| Silhouette gap (train − validation) | — | −0.0005 |
| Inertia (WCSS) | 99,302.13 | 19,648.13 |
| Davies-Bouldin index (train) | 1.0993 | — |
| Calinski-Harabasz index (train) | 2,892.00 | — |
| Cluster 0 size | 1,306 (14.85%) | 296 (15.70%) |
| Cluster 1 size | 7,491 (85.15%) | 1,589 (84.30%) |
| Test cluster sizes (not used for selection) | — | Cluster 0: 318 (16.86%); Cluster 1: 1,568 (83.14%) |

- **PCA:** 2 components fitted on training-standardised features only (`PC1` 38.14%, `PC2` 19.95%, cumulative 58.09%), used for 2D visualization only; clustering still uses all 15 features.
- **Alternative algorithms compared and excluded:** Agglomerative clustering (best non-degenerate configuration complete-linkage `K=2`, training silhouette `0.5064`, cluster sizes `8,660 / 137`, but no native out-of-sample `predict()`) and DBSCAN (no configuration satisfied viability criteria; best non-noise-subset silhouette `0.5193`, `65` noise points, `0.739%`, no native `predict()`).
- **Saved artifacts:** `Models/clustering/clustering_scaler.joblib`, `kmeans_model.joblib`, `clustering_pca.joblib`, `clustering_metadata.json`.
- **Interpretation rule:** cluster IDs are arbitrary descriptive groups, **not** defect classes, severity grades, or quality labels. Post-hoc label inspection showed moderate/mixed association only, and both clusters contain many defect-free images. Clustering was not integrated into quality assessment.

---

## 17. Quality Assessment

**Notebook:** `Notebooks/11_quality_assessment.ipynb` (26 cells, 0 errors) · **Outputs:** `Reports/quality_assessment/`

- Loaded existing `Models/trained_models/random_forest_model.joblib` read-only (SHA-256 `e1abb63bc690f70d1ece44808960cb13838c96e9fe636ed5bd0f35855aa178db`, verified unchanged, `0` warnings); generated and evaluated four independent binary predictions on train, validation, and once on held-out test.
- Threshold remained the existing approved default **`0.5`**; no threshold tuning.
- **Frozen prediction-count quality rules (`QR1–QR4`)** — defined and frozen (`RULES_FROZEN = True`) before test evaluation; inputs are only the four binary Random Forest predictions:

| Rule | Predicted positive class count `k` | Quality category | Test count | Test share |
|---|---|---:|---:|---:|
| `QR1` | `k = 0` | `No predicted defects` | 1,027 | 54.454% |
| `QR2` | `k = 1` | `Low predicted defect burden` | 806 | 42.736% |
| `QR3` | `k = 2` | `Moderate predicted defect burden` | 53 | 2.810% |
| `QR4` | `k >= 3` | `High predicted defect burden` | 0 | 0.000% |

- Rules do not use ground-truth labels, cluster IDs, metadata, or probability magnitudes for decisions. Probabilities appear only inside the human-readable `Assessment_Explanation` text.
- **K-Means context decision:** validation-only comparison against an explicit proxy reference burden tier (derived from true defect-label count `0 / 1 / 2 / ≥3`; **not** official quality ground truth) showed Random Forest-only exact tier match `0.8069`, versus `RF + KM-A 0.7188`, `RF + KM-B 0.6854`, and `RF + KM-C 0.8021`. Clustering context was therefore **not integrated** (`INTEGRATE_KMEANS = False`); quality assessment remains Random Forest-only.
- **Consistency:** Stage 11 test predictions reproduce Stage 9 Random Forest test metrics exactly at saved precision (Subset Accuracy `0.7667`, Hamming Loss `0.0691`, Macro-F1 `0.5975`, Micro-F1 `0.7365`, Weighted-F1 `0.7301`, Macro ROC-AUC `0.9458`, Micro ROC-AUC `0.9641`; max recomputed difference from rounded saved values `0.000046`).
- **Reference burden tier agreement on test (proxy only):** exact tier match `0.7959`, within-one tier `0.9894`, mean absolute tier difference `0.2147`, quadratic weighted kappa `0.6270`.
- **Outputs:** `Reports/quality_assessment/final_predictions.csv` is the held-out **test-only** prediction file (`1,886` rows × `11` columns: `ImageId`, four `Class_i_Prediction`, four `Class_i_Probability`, `Quality_Assessment`, `Assessment_Explanation`; no `Cluster_ID`). Separate `train_predictions.csv` (`8,797`), `validation_predictions.csv` (`1,885`), `test_predictions.csv` (`1,886`), and `all_predictions.csv` (`12,568` with `Split`) are also provided, along with `quality_assessment_report.md`, evaluation/rule/distribution/agreement CSVs, and four charts under `Reports/quality_assessment/visualizations/`.

---

## 18. Final Integration & Usage

**Modules:** `Inference/inference_pipeline.py` (reusable pipeline + CLI), `Inference/run_final_integration.py` (Phase 4 verification runner), `Inference/assets/ssim_reference_fb4ad0679.png` (frozen SSIM reference asset, SHA-256 `c535a74747387af8cd2cbf25e35d4873d525e6bf5627ea4708e2bc93b8ae01be`, byte-identical to `Processed/preprocessed_images/fb4ad0679.png`).

### Verified end-to-end integration results (Phase 4)

- **Raw test inference:** all `1,886` held-out test raw JPEGs processed end-to-end through preprocessing → 15 features → saved Random Forest → frozen quality rules: `0` failures in `86.97 s` with `8` worker threads (`46.1 ms/image` effective, `21.7 images/s` local CPU timing).
- **Preprocessing parity:** on a deterministic 64-image test sample, pipeline grayscale output matched saved Stage 3 processed PNGs `64/64` exactly (`max abs pixel diff = 0`).
- **Feature parity:** freshly re-extracted features matched saved Stage 4 test features on all `1,886` images; overall max absolute difference `7.276e-12` (tolerance `1e-9`; `Canny_Edge_Density` diff `0`). Single-threaded OpenCV mode is enforced during extraction because OpenCV 5.0 Canny output varies slightly with internal thread count; the pipeline restores the prior OpenCV thread setting afterwards.
- **Prediction parity vs canonical Stage 11 output:** `0` binary mismatches, maximum probability difference `4.441e-16`, `0` quality-category mismatches, `0` explanation-text mismatches across all `1,886 × 4` predictions.
- **Descriptive clustering parity:** separate method `apply_descriptive_clustering` matched Stage 10 test `Cluster_ID` on all `1,886` rows with `0` mismatches; not used by quality rules and not present in `final_predictions.csv`.
- **Validation suite:** `31/31` checks passed (`Reports/final_integration/final_validation_summary.csv`); `30/30` protected artifacts (all five models, clustering artifacts, prepared datasets, Features CSV, Stage 9/11 outputs, reference asset, notebooks 02–11) had identical SHA-256 hashes before and after integration.
- **CLI smoke tests:** raw-image CLI (`5` images with `2` workers) and precomputed-feature CLI (`1,886` test rows) both reproduced canonical Stage 11 predictions/categories; `0` `.fit(` calls and `0` `joblib.dump` calls in the inference module.
- **Notebook scan:** notebooks 02–11 have `0` error outputs; notebooks 10 and 11 are fully executed; `0` deep-learning imports.

### Final integration outputs (`Reports/final_integration/`)

- `final_integration_report.md` — Phase 4 integration report
- `final_system_architecture.md` — architecture, data contracts, leakage controls, limitations
- `final_project_checklist.md` — stage-by-stage final checklist
- `final_validation_summary.csv` — 31 check-level validation records
- `model_and_environment_summary.csv` — environment, data, model, rule, and pipeline summary
- `model_artifact_inventory.csv` — all five trained model artifacts, hashes, and status
- `feature_parity_by_feature.csv` — per-feature parity across 1,886 test images
- `prediction_parity_summary.csv` — prediction/schema parity checks
- `preprocessing_parity_sample.csv` — 64-image preprocessing parity evidence
- `descriptive_clusters_test.csv` — separate descriptive cluster output for test rows
- `pipeline_test_predictions.csv` — end-to-end pipeline test predictions (identical to canonical finals)
- `cli_smoke_predictions.csv`, `notebook_verification.csv` — CLI smoke output and notebook verification table

### How to run

The active Python environment is `C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe`. (Bare `python` in PowerShell may hit the Windows Store stub.)

**Re-run the Phase 4 integration verifier (reprocesses all 1,886 test raw images):**

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" "Inference\run_final_integration.py"
```

**Predict from raw images (CLI):**

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" "Inference\inference_pipeline.py" `
  --image-dir "Dataset\train_images" `
  --image-ids 005f02e20.jpg 00762aa3b.jpg `
  --output-csv "Reports\final_integration\my_predictions.csv" `
  --workers 8
```

Optional separate descriptive clustering output (never mixed into quality rules):

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" "Inference\inference_pipeline.py" `
  --image-dir "Dataset\train_images" `
  --image-ids 005f02e20.jpg 00762aa3b.jpg `
  --output-csv "Reports\final_integration\my_predictions.csv" `
  --clusters-output-csv "Reports\final_integration\my_descriptive_clusters.csv" `
  --workers 8
```

The optional cluster CSV has columns `ImageId`, `Descriptive_Cluster_ID`, `Descriptive_PC1`, `Descriptive_PC2`.

**Predict from a precomputed feature CSV (CLI):**

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" "Inference\inference_pipeline.py" `
  --features-csv "Prepared\test_dataset.csv" `
  --output-csv "Reports\final_integration\my_predictions.csv"
```

**Python API:**

```python
import sys
sys.path.insert(0, "Inference")
from inference_pipeline import load_pipeline

pipe = load_pipeline()  # loads saved RF and optional clustering artifacts read-only
features, predictions = pipe.predict_images(
    ["Dataset/train_images/005f02e20.jpg"],
    image_ids=["005f02e20.jpg"],
)
print(predictions[["ImageId", "Quality_Assessment", "Assessment_Explanation"]])
```

**Optional descriptive clustering from features:**

```python
clusters = pipe.apply_descriptive_clustering(features)
# columns: ImageId, Descriptive_Cluster_ID, Descriptive_PC1, Descriptive_PC2
```

**Execute a notebook** (example for Notebook 11; adjust notebook filename as needed):

```powershell
& "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "Notebooks\11_quality_assessment.ipynb"
```

---

## 19. Results, Limitations & Future Scope

### Verified results summary

| Area | Verified result |
|---|---|
| Data integrity | `12,568` readable images; `7,095` valid annotations; `0` invalid records; `427` multi-label images preserved |
| Preprocessing | `12,568/12,568` processed; lossless grayscale PNGs; `0` failures |
| Feature extraction | `12,568 × 16` feature table; `15` features; `0` failures/missing/infinite; `21/21` checks |
| Splits | Train `8,797` / validation `1,885` / test `1,886`; `0` overlap; multi-label stratified (`random_state=42`) |
| Random Forest validation | Macro-F1 `0.5978`, Micro-F1 `0.7428`, Weighted-F1 `0.7377`, Subset Accuracy `0.7740`, Hamming Loss `0.0678` |
| Random Forest held-out test | Subset Accuracy `0.7667`, Hamming Loss `0.0691`, Macro-F1 `0.5975`, Micro-F1 `0.7365`, Weighted-F1 `0.7301`, Macro ROC-AUC `0.9458`, Micro ROC-AUC `0.9641` |
| Stage 10 clustering | K-Means `K = 2` selected; train/val silhouette `0.3545 / 0.3549`; PCA 2 components explain `58.09%`; descriptive only |
| Stage 11 quality assessment | Frozen `QR1–QR4`; test: `No predicted defects` `1,027` (`54.45%`), `Low` `806` (`42.74%`), `Moderate` `53` (`2.81%`), `High` `0`; RF-only retained |
| Phase 4 integration | `1,886/1,886` raw test images processed end-to-end in `86.97 s`; feature max diff `7.276e-12`; `0` prediction/category/explanation mismatches; `31/31` checks passed; `30/30` protected hashes unchanged |

### Limitations

- **No official quality ground truth:** the dataset contains defect masks/labels only. Quality categories are prediction-count-based defect-burden descriptors; reference burden tiers are a proxy derived from true label counts, not industrial acceptance grades.
- **Minority class performance:** `Class_2` has only `37` test positives (`1.96%`) and test F1 `0.5057`; `Class_4` recall is `0.3250`; probabilities are not calibrated.
- **High burden absent on test:** zero test images received `High predicted defect burden` (`k ≥ 3`), so that category is defined but untested on this split.
- **Clustering adds no reliable quality improvement:** validation comparison rejected K-Means context modifiers; clusters are arbitrary descriptive groups, not labels or grades.
- **Feature-selection nuance:** the selection analysis marked 3 of 15 features as excluded/redundant, but the approved vector and all existing trained models retain all 15; no models were retrained.
- **Determinism / environment sensitivity:** exact feature parity relies on active versions (especially OpenCV 5.0.0) and single-threaded OpenCV extraction mode for Canny determinism; other environments may show tiny floating-point differences. `Trained_models` require compatible scikit-learn version (`1.7.2` used here) to load without version warnings.
- **No production deployment:** this repository provides local CPU Python/CLI/CSV inference and academic analysis only — no REST API, UI, database, containerization, edge deployment, or real-time plant integration is implemented or claimed.
- **Worktree state:** Stage 10, Stage 11, Phase 4 artifacts, and this README are new uncommitted/untracked deliverables; no commit or push was performed.

### Future scope

- Obtain domain-expert-labeled quality grades and validate any assessment layer against them before operational use.
- Improve minority-class (`Class_2`, `Class_4`) performance with approved additional data or cost-sensitive methods — evaluating on validation only and keeping test untouched.
- Explore additional traditional handcrafted features or alternative traditional classifiers under the same leakage controls, if approved.
- Add probability calibration analysis and drift/uncertainty reporting for any future deployment.
- Package the verified inference module behind a local service or UI only after separate engineering review and validation; none is claimed here.

---

**Final status:** All required project deliverables (Notebooks 02–11, existing five trained models, clustering artifacts, quality-assessment outputs, Phase 4 inference module and reports, charts, and README) are present and verified. Traditional ML only; no deep learning; no fabricated ground truth or certification claims; no commit or push.
