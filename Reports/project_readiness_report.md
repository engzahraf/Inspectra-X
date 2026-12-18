# Inspectra-X — Project Readiness Report (Phase 1 Inspection)

**Date:** December 19, 2026  
**Project:** Inspectra-X – ML-Based Automated Steel Surface Defect Classification and Quality Assessment System  
**Repository Branch:** `feature/ml-pipeline`  
**Working Tree Status:** Clean (`nothing to commit, working tree clean`), up to date with `origin/feature/ml-pipeline`

---

## 1. Summary of Inspection Findings

Stages 1–9 are complete, intact, and verified on disk. The 15 handcrafted image features in `Features/steel_defect_features.csv` and `Prepared/*.csv` were extracted purely from preprocessed grayscale images without using `EncodedPixels` or `ClassId` ground-truth masks (verified in `Notebooks/04_feature_extraction.ipynb` and `Reports/feature_extraction/feature_validation_report.csv`). All five trained models load cleanly with **zero warnings** in the active Python `3.10.11` / `scikit-learn 1.7.2` environment, and Random Forest test evaluation metrics match `Reports/model_evaluation/test_evaluation_metrics.csv` exactly.

Stages 10 (Unsupervised Clustering), 11 (Quality Assessment), and 12 (Final Integration) have not yet been created and are ready for implementation.

---

## 2. Files Found

### 2.1 Git & Configuration
- `.gitignore` (ignores `Dataset/`, `Processed/preprocessed_images/`, `venv/`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, IDE files)

### 2.2 Raw, Cleaned, Preprocessed, and Feature Data
- `Dataset/train.csv` (original Severstal annotations)
- `Dataset/train_images/` (`12,568` `.jpg` images, `1600 × 256`)
- `Cleaned/train_cleaned.csv` (Stage 2 cleaned annotations)
- `Processed/preprocessed_images/` (`12,568` lossless 8-bit grayscale `.png` images, `1600 × 256`)
- `Features/steel_defect_features.csv` (15 image-only handcrafted features for `12,568` images)

### 2.3 Prepared Datasets (`Prepared/`)
All four expected CSVs exist with exact schema (`ImageId` + 15 numerical features + `Class_1`, `Class_2`, `Class_3`, `Class_4`), zero missing values, zero infinite values, and zero duplicate `ImageId`s:
- `Prepared/steel_defect_ml_dataset.csv`: `12,568` rows × `20` columns
- `Prepared/train_dataset.csv`: `8,797` rows × `20` columns (`70.0%`)
- `Prepared/validation_dataset.csv`: `1,885` rows × `20` columns (`15.0%`)
- `Prepared/test_dataset.csv`: `1,886` rows × `20` columns (`15.01%`)

Exact 15-feature order verified across all prepared files:
`GLCM_Contrast`, `GLCM_Correlation`, `GLCM_Energy`, `LBP_Histogram_Entropy`, `Gabor_Response_Energy`, `Canny_Edge_Density`, `Sobel_Edge_Magnitude_Mean`, `Laplacian_Edge_Variance`, `Connected_Component_Count`, `Largest_Component_Solidity`, `Defect_Aspect_Ratio`, `Skeleton_Branching_Complexity`, `Image_Entropy`, `SSIM_to_Reference`, `Fourier_Peak_Frequency`.

### 2.4 Completed Notebooks (`Notebooks/`)
- `Notebooks/02_data_cleaning.ipynb`
- `Notebooks/03_image_preprocessing.ipynb`
- `Notebooks/04_feature_extraction.ipynb`
- `Notebooks/05_dataset_preparation.ipynb`
- `Notebooks/06_exploratory_data_analysis.ipynb`
- `Notebooks/07_feature_selection.ipynb`
- `Notebooks/08_model_training.ipynb`
- `Notebooks/09_model_evaluation.ipynb`

### 2.5 Existing Reports (`Reports/`)
- `Reports/cleaning/` (5 CSV reports)
- `Reports/preprocessing/` (3 CSV reports)
- `Reports/feature_extraction/` (3 CSV reports)
- `Reports/dataset_preparation/` (4 CSV reports)
- `Reports/eda/` (5 CSV reports, 8 PNG visualizations)
- `Reports/feature_selection/` (5 CSV reports, 1 PNG visualization)
- `Reports/model_training/` (3 CSV reports)
- `Reports/model_evaluation/` (8 CSV reports, 4 PNG comparison charts, plus validation & test confusion matrices in `confusion_matrices/` and `test_confusion_matrices/`)

---

## 3. Missing / Not-Yet-Created Files

- `README.md` (not present in repository root)
- `Notebooks/10_clustering.ipynb` (Stage 10 — to be created)
- `Notebooks/11_quality_assessment.ipynb` (Stage 11 — to be created)
- `Models/clustering/` directory and clustering artifacts (to be created in Stage 10)
- `Reports/clustering/` directory and clustering reports/visualizations (to be created in Stage 10)
- `Reports/quality_assessment/` directory and quality assessment reports/visualizations (to be created in Stage 11)
- `Reports/final_integration/` directory and final integration report (to be created in Phase 4)

---

## 4. Existing Models & Compatibility Verification

All five multi-label (`OneVsRestClassifier`) models exist under `Models/trained_models/`:

| Model File | Algorithm | Scaler Included | `n_features_in_` | Feature Order Matches Dataset | Load Warnings (Python 3.10.11 / sklearn 1.7.2) |
|---|---|---|---:|---|---:|
| `random_forest_model.joblib` | Random Forest Classifier | No | 15 | Yes | 0 |
| `xgboost_model.joblib` | XGBoost Classifier | No | 15 | Yes | 0 |
| `knn_model.joblib` | K-Nearest Neighbors (KNN) | Yes (`StandardScaler`) | 15 | Yes | 0 |
| `logistic_regression_model.joblib` | Logistic Regression | Yes (`StandardScaler`) | 15 | Yes | 0 |
| `svm_model.joblib` | Support Vector Machine (SVM) | Yes (`StandardScaler`) | 15 | Yes | 0 |

### Model Compatibility Warnings & Environment Notes
1. **Active Local Environment Matches Training Environment:** Models were trained in `Notebooks/08_model_training.ipynb` using **Python 3.10.11** and **scikit-learn 1.7.2**. The current local Python installation (`C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe`, Jupyter kernel `python3`) runs **Python 3.10.11** with **scikit-learn 1.7.2**, so all five `.joblib` models deserialize with **0 warnings**.
2. **Historical Notebook 09 Environment Mismatch:** `Notebooks/09_model_evaluation.ipynb` shows metadata from a later execution environment (**Python 3.14.6**, **scikit-learn 1.9.1**, **xgboost 3.4.1**, **pandas 3.1.1**, **numpy 2.5.4**), which logged `InconsistentVersionWarning` (e.g., 812 warnings on `random_forest_model.joblib` when unpickling `1.7.2` estimators in `1.9.1`). If future users open the saved models in scikit-learn `1.9.1+`, those `InconsistentVersionWarning` messages will reappear; therefore, keeping Python `3.10.11` + `scikit-learn 1.7.2` for Stages 10–11 ensures full binary compatibility without resaving Stage 8 models.
3. **Windows `python` PATH Alias:** Calling bare `python` in PowerShell invokes the Windows Store alias rather than Python 3.10.11. Execution should explicitly use `py -3.10` or `C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe` (and Jupyter kernel `python3`).

---

## 5. Installed Package Versions (Active Python 3.10.11 Environment)

| Package | Installed Version |
|---|---|
| Python | `3.10.11` |
| pandas | `2.3.3` |
| numpy | `2.2.6` |
| scikit-learn | `1.7.2` |
| scipy | `1.15.3` |
| xgboost | `3.2.0` |
| matplotlib | `3.10.9` |
| seaborn | `0.13.2` |
| joblib | `1.6.0` |
| opencv-python (`cv2`) | `5.0.0` |
| scikit-image (`skimage`) | `0.25.2` |
| nbformat | `5.11.1` |
| nbclient | `0.11.0` |

---

## 6. Existing Stage 9 Evaluation Outputs (Verified)

From `Reports/model_evaluation/test_evaluation_metrics.csv` (1,886 test samples):

| Model | Macro F1 | Micro F1 | Weighted F1 | Hamming Loss | Macro ROC-AUC | Micro ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.5975 | 0.7365 | 0.7301 | 0.0691 | 0.9458 | 0.9641 |
| XGBoost | 0.5898 | 0.7267 | 0.7119 | 0.0684 | 0.9415 | 0.9607 |
| KNN | 0.5054 | 0.6826 | 0.6689 | 0.0830 | 0.8516 | 0.9101 |
| SVM | 0.4835 | 0.6072 | 0.6751 | 0.1466 | 0.9241 | 0.9492 |
| Logistic Regression | 0.3572 | 0.4588 | 0.5760 | 0.2549 | 0.8418 | 0.8200 |

Read-only verification of `Models/trained_models/random_forest_model.joblib` on `Prepared/test_dataset.csv` reproduced all reported Random Forest metrics (`Macro F1 = 0.5975`, `Micro F1 = 0.7365`, `Weighted F1 = 0.7301`, `Hamming Loss = 0.0691`, `Macro ROC-AUC = 0.9458`, `Micro ROC-AUC = 0.9641`) and confirmed `predict()` matches `(predict_proba() >= 0.5)`.

**Key Existing Limitation:** `Class_2` is severely imbalanced (`247` total positive samples = `1.97%`; only `37` positive samples in validation and `37` in test), and `Class_4` also shows lower recall (`0.3250` on test for Random Forest).

---

## 7. Problems & Risks Discovered

1. **No Unresolved Data Leakage Found:** Inspection of `Notebooks/04_feature_extraction.ipynb` confirms that the morphological features (`Connected_Component_Count`, `Largest_Component_Solidity`, `Defect_Aspect_Ratio`, `Skeleton_Branching_Complexity`) are computed purely from image-based Gaussian residual hysteresis segmentation, never from `EncodedPixels` or `ClassId`. Note that 3 images have no candidate morphological component and fall back cleanly to `0.0` (documented in `Reports/feature_extraction/feature_validation_report.csv`).
2. **Feature Skewness & Outliers:** Stage 6 EDA (`Reports/eda/descriptive_statistics.csv` and `outlier_analysis.csv`) shows strong right-skewness in features like `Defect_Aspect_Ratio` (skewness `9.83`, max `119.0`), `Gabor_Response_Energy` (skewness `3.17`), `Laplacian_Edge_Variance` (skewness `3.14`), and `GLCM_Contrast` (skewness `2.64`), plus left-skewness in `LBP_Histogram_Entropy` (`-3.17`) and `Image_Entropy` (`-2.19`). Outliers were intentionally retained, so Stage 10 clustering must use `StandardScaler` (fitted on training data only) and carefully interpret distance-based clustering behavior.
3. **Hardcoded Historical Paths in Older Reports:** Earlier summary CSVs reference `D:\Projects\Ongoing\Inspectra X\ML\...` (prior folder name before `New folder\Inspectra-X`). All new notebooks (`10_clustering.ipynb` and `11_quality_assessment.ipynb`) should resolve paths dynamically via `pathlib.Path` relative to project root (`..` when executed inside `Notebooks/`).
4. **No Reusable Python Extraction Module Yet:** The preprocessing (`03`) and feature extraction (`04`) functions currently reside inside notebooks rather than a standalone `.py` module. Any Phase 4 integration module must either wrap the exact `03` & `04` logic without altering definitions or clearly document how raw/preprocessed images connect to the saved models.

---

## 8. Recommended Actions

1. **Preserve Completed Stages 1–9:** Do not modify `Notebooks/02–09`, `Features/`, `Prepared/`, or `Models/trained_models/`.
2. **Execute Stage 10 (`Notebooks/10_clustering.ipynb`):** Perform strictly unsupervised clustering using the 15 numerical features only, fitting `StandardScaler` on `train_dataset.csv` only, evaluating K-Means across a principled `K` range (elbow + silhouette), comparing Agglomerative Clustering / DBSCAN strictly on training data (and documenting out-of-sample assignment limitations), visualizing with training-fitted 2D PCA, and running post-hoc label interpretation separately.
3. **Execute Stage 11 (`Notebooks/11_quality_assessment.ipynb`):** Load `Models/trained_models/random_forest_model.joblib` as-is, analyze predicted probabilities and error patterns on train/validation splits only, design and freeze transparent rule-based defect-burden quality categories (`No predicted defects`, `Low predicted defect burden`, `Moderate predicted defect burden`, `High predicted defect burden`), evaluate whether K-Means `Cluster_ID` adds non-leaking explanatory value, and perform a single final evaluation on `test_dataset.csv`.
4. **Execute Phase 4 (Final Integration):** Document and verify the end-to-end architecture, optionally provide a verified reusable inference helper matching Notebooks 03 & 04 exactly, and generate `Reports/final_integration/` outputs.
