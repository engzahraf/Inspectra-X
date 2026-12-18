# Inspectra-X — Stage 10 Unsupervised Clustering Report

**Notebook:** `Notebooks/10_clustering.ipynb`  
**Primary model:** scikit-learn `KMeans` (`K = 2`), reusable via native `predict()`  
**Inputs:** 15 approved handcrafted features only (no `ImageId`, no `Class_1..4`)  
**Splits:** training `8,797`, validation `1,885`, test `1,886`

---

## 1. Objective and Leakage Controls

Cluster steel-surface images in the standardised 15-feature space **without target labels**, test whether
unsupervised structure aligns with defect patterns only post-hoc, and provide a reusable clustering component
for Stage 11 quality assessment if useful.

- **Feature list and exact order** (preserved from Stage 4):
  `GLCM_Contrast, GLCM_Correlation, GLCM_Energy, LBP_Histogram_Entropy, Gabor_Response_Energy, Canny_Edge_Density, Sobel_Edge_Magnitude_Mean, Laplacian_Edge_Variance, Connected_Component_Count, Largest_Component_Solidity, Defect_Aspect_Ratio, Skeleton_Branching_Complexity, Image_Entropy, SSIM_to_Reference, Fourier_Peak_Frequency`.
- `StandardScaler` and `PCA` were fitted on the **training split only** (`8,797` rows); validation
  and test were only transformed/projected.
- K-Means `K`, algorithm choice, and all comparison parameters were chosen using **training features and
  validation features only**; target labels were opened in Step 5 strictly for post-hoc interpretation.
- Test labels never entered model selection, tuning, or threshold/rule development.
- No existing classification model, dataset, or notebook `02–09` was modified.

---

## 2. Step 1 — Scaling

Training-only `StandardScaler` saved to `Models/clustering/clustering_scaler.joblib`.
Per-feature training means/stds and transformed split moments are recorded in `Reports/clustering/scaling_summary.csv`;
training scaled columns have mean 0 and std 1 as expected.

---

## 3. Step 2 — K-Means Sweep and Selection (`K = 2..10`)

Configuration: `init='k-means++'`, `n_init=10`, `max_iter=300`, `random_state=42`; full 8,797-row
training silhouette (no sampling).

| K | Inertia | Silhouette_Train | Silhouette_Validation | Davies_Bouldin_Train | Calinski_Harabasz_Train | Min_Cluster_Size | Max_Cluster_Share_Pct | Selected |
|---|---|---|---|---|---|---|---|---|
| 2 | 99302.1341 | 0.3545 | 0.3549 | 1.0993 | 2892.0018 | 1,306 | 85.1540 | yes |
| 3 | 79260.9326 | 0.2968 | 0.2816 | 1.3483 | 2923.2032 | 1,220 | 67.0683 |  |
| 4 | 72131.4729 | 0.1719 | 0.1788 | 1.6794 | 2430.8868 | 952 | 38.1721 |  |
| 5 | 66323.9775 | 0.1923 | 0.1958 | 1.5428 | 2175.0388 | 414 | 41.9802 |  |
| 6 | 61470.5550 | 0.1744 | 0.1778 | 1.4632 | 2016.0190 | 52 | 33.4660 |  |
| 7 | 56257.9831 | 0.1945 | 0.1939 | 1.3982 | 1971.2097 | 53 | 37.2854 |  |
| 8 | 52628.0334 | 0.1824 | 0.1792 | 1.4125 | 1892.5410 | 52 | 24.8835 |  |
| 9 | 49817.5010 | 0.1946 | 0.1907 | 1.4591 | 1811.1753 | 53 | 25.3950 |  |
| 10 | 47469.1744 | 0.1839 | 0.1837 | 1.4402 | 1737.6837 | 53 | 18.6427 |  |

**Pre-declared selection protocol:** highest training silhouette subject to (a) at least 90% of the maximum training
silhouette, (b) `|train − validation|` silhouette gap ≤ 0.05, and (c) smallest cluster ≥ 1% of training rows.
Elbow was a cross-check, not a hard constraint.

- **Selected: `K = 2`** — train silhouette **0.3545**, validation silhouette
  **0.3549** (gap -0.0005), training inertia
  **99,302.13**, Davies-Bouldin **1.0993**, Calinski-Harabasz
  **2,892.00**.
- **Honest tension documented:** the elbow knee is at `K = 3` (inertia drop 20.18% from `K=2`→`3`, then <10% per step)
  and Calinski-Harabasz is marginally higher at `K = 3` (2,923.20 vs 2,892.00). However `K = 3` has lower silhouette
  (0.2968 train / 0.2816 validation) and a larger train-validation gap (0.0152); `K = 2` was retained by the pre-declared
  silhouette-and-stability protocol. `K ≥ 6` creates small clusters (52–53 samples, 0.59%) that fail the ≥1% rule.
- Charts: `Reports/clustering/visualizations/elbow_curve.png`, `silhouette_comparison.png`.
- Saved model reload verified; validation and test assignments use native `predict()` only.

---

## 4. Step 3 — Algorithm Comparison on Identical Scaled Training Data

### Agglomerative Clustering (`linkage ∈ {ward, average, complete}`, `K = 2..6`; 15 configurations)

Eligible (non-degenerate, every cluster ≥1% of training) configurations:

| Linkage | K | Silhouette_Train | Davies_Bouldin_Train | Calinski_Harabasz_Train | Min_Cluster_Size | Cluster_Sizes |
|---|---|---|---|---|---|---|
| ward | 2 | 0.3303 | 1.2232 | 2767.1103 | 1,527 | 7270, 1527 |
| ward | 3 | 0.2422 | 1.5576 | 2482.8239 | 1,527 | 1527, 5408, 1862 |
| ward | 4 | 0.2245 | 1.4309 | 2076.4748 | 362 | 1165, 5408, 1862, 362 |
| complete | 2 | 0.5064 | 0.8571 | 753.2242 | 137 | 8660, 137 |

- **Best eligible config:** complete linkage, `K = 2` — silhouette **0.5064**, Davies-Bouldin
  0.8571, Calinski-Harabasz 753.22, sizes
  `[8660, 137]` (smallest 137 images = 1.56%).
- Average linkage's high silhouette (e.g. `K=2`: 0.6964) is a **chaining artifact** producing a 17-image cluster (0.19%);
  excluded by the non-degeneracy rule. Ward `K=2` (closest analogue to K-Means) scores 0.3303 < K-Means 0.3545.
- Complete `K=2`'s higher silhouette comes from isolating only 137 extreme images against a 98.44% dominant cluster, with
  much lower between-cluster variance structure (CH 753.22 vs K-Means 2,892.00).
- **Out-of-sample limitation:** no native `predict()`; no surrogate assignment invented. Training-only comparison.

### DBSCAN (`eps ∈ {0.5..3.5}` × `min_samples ∈ {5,10,20}`; 30 configurations)

- k-distance percentiles on training data (`Reports/clustering/dbscan_k_distance_percentiles.csv`) justified the `eps` grid.
- **30 configurations evaluated, 0 warnings.** 22 produced ≥2 clusters; 17 had ≤10% noise; 7 had every cluster
  ≥1%; **0 satisfied all three viability conditions** (≥2 clusters, ≤10% noise, every cluster ≥1% of training).
- **Closest-to-viable attempt (reported only):** `eps = 3.0`, `min_samples = 10` →
  2 clusters `[8708, 24]`, noise 65
  (0.739%), non-noise silhouette 0.5193,
  smallest cluster 24 images (0.273%) — fails non-degeneracy.
- **Verdict: unsuitable** for this 15-dimensional heavy-tailed feature space; excluded from the pipeline. High non-noise
  silhouettes are optimistic artifacts (noise removed; tiny peripheral cluster vs one dominant cluster) and are not
  directly comparable to full-data metrics.

### Unified comparison (`Reports/clustering/clustering_evaluation.csv`)

| Algorithm | Configuration | N_Clusters | Noise_Pct | Silhouette | Davies_Bouldin | Calinski_Harabasz | Min_Cluster_Size | Supports_Out_Of_Sample_Prediction |
|---|---|---|---|---|---|---|---|---|
| K-Means | K-Means (K=2) | 2 | 0.0000 | 0.3545 | 1.0993 | 2892.0018 | 1,306 | Yes (native predict) |
| Agglomerative | Agglomerative (linkage=complete, K=2) | 2 | 0.0000 | 0.5064 | 0.8571 | 753.2242 | 137 | No (no native predict) |
| DBSCAN | DBSCAN (closest-to-viable attempt: eps=3.0, min_samples=10) | 2 | 0.7390 | 0.5193 | 0.6462 | 142.9334 | 24 | No (no native predict) |

*DBSCAN metrics use the non-noise subset only (optimistic); K-Means and Agglomerative use all 8,797 training rows.
Only K-Means provides a native `predict()` for unseen images.

**Decision:** K-Means (`K = 2`) remains the primary reusable clustering model. Agglomerative and DBSCAN are
documented training-only comparisons and are not integrated.

---

## 5. Step 4 — PCA 2D Visualization (Fitted on Training Data Only)

| Component | Explained_Variance | Explained_Variance_Pct | Cumulative_Explained_Variance_Pct |
|---|---|---|---|
| PC1 | 5.72 | 38.14 | 38.14 |
| PC2 | 2.99 | 19.95 | 58.09 |

- PC1 explains **38.14%** and PC2 **19.95%**;
  together **58.09%** of standardised feature variance.
- PCA is a **visualization tool only** — it does not replace the 15-feature K-Means model. Saved artifact:
  `Models/clustering/clustering_pca.joblib` (reload reproduces train/validation/test projections).
- Chart shows training and validation projections in **separate panels**, coloured by K-Means cluster with projected
  centroids: `Reports/clustering/visualizations/pca_clusters.png`.

---

## 6. Step 5 — Post-hoc Cluster Interpretation (Labels Used Only Here)

| Split | Cluster_ID | N_Images | Share_of_Split_Pct | Defect_Free_Pct | Class_1_Pct | Class_2_Pct | Class_3_Pct | Class_4_Pct | Single_Label_Pct | Multi_Label_2plus_Pct | Mean_True_Label_Count |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0 | 1,306 | 14.85 | 37.44 | 12.86 | 4.82 | 46.09 | 0.54 | 60.80 | 1.76 | 0.64 |
| train | 1 | 7,491 | 85.15 | 48.52 | 6.14 | 1.47 | 40.09 | 7.40 | 47.88 | 3.59 | 0.55 |
| validation | 0 | 296 | 15.70 | 34.12 | 16.89 | 4.39 | 45.27 | 0.68 | 64.53 | 1.35 | 0.67 |
| validation | 1 | 1,589 | 84.30 | 49.47 | 5.29 | 1.51 | 40.15 | 7.43 | 46.70 | 3.84 | 0.54 |
| test | 0 | 318 | 16.86 | 36.16 | 13.84 | 5.03 | 46.54 | 0.94 | 61.32 | 2.52 | 0.66 |
| test | 1 | 1,568 | 83.14 | 49.49 | 5.80 | 1.34 | 39.86 | 7.46 | 46.56 | 3.95 | 0.54 |

**Feature profile (training):**

- **Cluster 0** (`1,306` images, 14.85%):
  high `GLCM_Energy` (+2.11 SD), `GLCM_Correlation` (+0.93 SD), `Defect_Aspect_Ratio` (+0.58 SD);
  low `LBP_Histogram_Entropy` (−1.92 SD), `Image_Entropy` (−1.91 SD), `SSIM_to_Reference` (−1.56 SD),
  `Sobel_Edge_Magnitude_Mean` (−1.32 SD), `Connected_Component_Count` (−0.87 SD), `Canny_Edge_Density` (−0.85 SD).
- **Cluster 1** (`7,491` images, 85.15%): mildly higher `LBP_Histogram_Entropy` (+0.34 SD), `Image_Entropy` (+0.33 SD),
  `SSIM_to_Reference` (+0.27 SD); lower `GLCM_Energy` (−0.37 SD), `GLCM_Correlation` (−0.16 SD). A large, heterogeneous group.

**Label associations (training, descriptive only):**

- **Cluster 0** is enriched for `Class_1` (12.86%, 1.80×), `Class_2` (4.82%, 2.45×), and the `C1+C2` combination
  (1.30% vs 0.31% overall, 4.24×), and almost lacks `Class_4` (0.54%, 0.08×). Yet 37.44% are defect-free and `Class_3`
  is still the largest class label (46.10%).
- **Cluster 1** is enriched for `Class_4` (7.40%, 1.16×), multi-label 2+ images (3.59%, 1.08×), and `C3+C4`
  (2.55% within cluster, 191 images, 1.17×). Still 48.52% defect-free and mixed across classes.
- Cluster proportions and label tendencies are consistent in validation and test.

**Verdict:** Clusters show a **moderate, descriptive relationship** with defect patterns (low-entropy/CM-energy vs
higher-entropy group), but they are **not defect classes, not severity grades, and not quality categories**. Cluster IDs
are arbitrary and both clusters contain many defect-free images. Use in Stage 11, if any, must be as optional context
through native `predict()` only, never as a severity target.

---

## 7. Warnings, Integrity, and Limitations

- **Algorithm warnings:** none (DBSCAN 30/30 configurations clean; Agglomerative and K-Means raised none).
- **K-Means re-save note:** deterministic notebook re-execution can change saved cluster centres at floating-point ULP
  level (max observed centre difference `4.44e-16`, inertia difference `0.0`, identical train/validation/test predictions).
- **Scaler artifact** remained byte-identical across re-runs.
- **Feature space is standardised, heavy-tailed, 15-D**; distance-based clustering shows modest silhouette (~0.35);
  clusters partly reflect dominant variance directions (GLCM energy/entropy/edge statistics), not pure defect semantics.
- **PCA 2D view** preserves only 58.09% variance; overlap in the plot is expected and
  does not by itself validate or invalidate clusters.
- **No quality reference labels exist** in the dataset; no accuracy/severity claims can be made for clusters.
- **No deep learning** was used anywhere in Stage 10.

---

## 8. Deliverables

**Models (`Models/clustering/`):** `kmeans_model.joblib`, `clustering_scaler.joblib`, `clustering_pca.joblib`,
`clustering_metadata.json`.

**Reports (`Reports/clustering/`):** `scaling_summary.csv`, `elbow_results.csv`, `silhouette_results.csv`,
`kmeans_selection_summary.csv`, `agglomerative_parameter_scan.csv`, `dbscan_parameter_scan.csv`,
`dbscan_k_distance_percentiles.csv`, `clustering_evaluation.csv`, `pca_explained_variance.csv`,
`cluster_assignments.csv`, `cluster_distribution.csv`, `cluster_feature_profile.csv`,
`cluster_multilabel_patterns.csv`, `cluster_interpretation.csv`, `clustering_summary.csv`, `clustering_report.md`.

**Visualizations (`Reports/clustering/visualizations/`):** `elbow_curve.png`, `silhouette_comparison.png`,
`pca_clusters.png`, `cluster_distribution.png`.
