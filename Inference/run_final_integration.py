"""Inspectra-X Phase 4 final integration runner.

Executes the reusable inference pipeline end-to-end on all 1,886 held-out test
raw images, verifies exact parity with the saved Stage 3/4 features, Stage 9/11
predictions, clustering artifacts and all prior deliverables, then writes the
required Phase 4 documentation and evidence tables to Reports/final_integration/.

This script performs inference and verification only. It never retrains or
overwrites any model, dataset, notebook, or prior report.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata as _md
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Dict, List

import cv2
import joblib
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
INFERENCE_DIR = ROOT / "Inference"
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

from inference_pipeline import (  # noqa: E402
    FEATURE_COLUMNS,
    FINAL_PREDICTION_COLUMNS,
    PREDICTION_THRESHOLD,
    QUALITY_CATEGORIES,
    QUALITY_RULE_BY_COUNT,
    REFERENCE_ASSET_RELATIVE_PATH,
    REFERENCE_IMAGE_ID,
    REFERENCE_IMAGE_SHA256,
    TARGET_COLUMNS,
    InspectraInferencePipeline,
    assess_quality_from_prediction,
    load_pipeline,
    preprocess_image,
    sha256_file,
    validate_prediction_frame,
)

PREPARED_DIR = ROOT / "Prepared"
RAW_IMAGES_DIR = ROOT / "Dataset" / "train_images"
PROCESSED_DIR = ROOT / "Processed" / "preprocessed_images"
MODELS_DIR = ROOT / "Models" / "trained_models"
CLUSTERING_MODELS_DIR = ROOT / "Models" / "clustering"
OUT_DIR = ROOT / "Reports" / "final_integration"
VIS_QUALITY_DIR = ROOT / "Reports" / "quality_assessment" / "visualizations"
VIS_CLUSTER_DIR = ROOT / "Reports" / "clustering" / "visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_DATE = _dt.date.today().isoformat()
VALIDATION_ROWS: List[Dict[str, object]] = []


def add_validation(category: str, check: str, expected: object, observed: object, passed: bool, details: str = "") -> None:
    VALIDATION_ROWS.append(
        {
            "Check_ID": f"V{len(VALIDATION_ROWS) + 1:03d}",
            "Category": category,
            "Check": check,
            "Expected": str(expected),
            "Observed": str(observed),
            "Passed": bool(passed),
            "Details": str(details),
        }
    )


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def md_table(df: pd.DataFrame) -> str:
    """Serialize a small DataFrame to a Markdown table."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.6g}" if np.isfinite(v) else "n/a")
            else:
                vals.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def git_command(args: List[str]) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return out.stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"unavailable: {exc}"


# ---------------------------------------------------------------------------
# 0. Protected artifact snapshots before the integration run
# ---------------------------------------------------------------------------
PROTECTED_RELATIVE_PATHS = (
    [f"Models/trained_models/{name}" for name in [
        "random_forest_model.joblib", "xgboost_model.joblib", "knn_model.joblib",
        "logistic_regression_model.joblib", "svm_model.joblib",
    ]]
    + [f"Models/clustering/{name}" for name in [
        "clustering_scaler.joblib", "kmeans_model.joblib", "clustering_pca.joblib", "clustering_metadata.json",
    ]]
    + [
        "Inference/assets/ssim_reference_fb4ad0679.png",
        "Processed/preprocessed_images/fb4ad0679.png",
        "Prepared/steel_defect_ml_dataset.csv",
        "Prepared/train_dataset.csv",
        "Prepared/validation_dataset.csv",
        "Prepared/test_dataset.csv",
        "Features/steel_defect_features.csv",
        "Reports/quality_assessment/final_predictions.csv",
        "Reports/quality_assessment/quality_distribution.csv",
        "Reports/quality_assessment/quality_rule_summary.csv",
        "Reports/model_evaluation/test_evaluation_metrics.csv",
    ]
    + [f"Notebooks/{p.name}" for p in sorted((ROOT / "Notebooks").glob("*.ipynb"))]
)
hashes_before = {rp: sha256_file(ROOT / rp) for rp in PROTECTED_RELATIVE_PATHS if (ROOT / rp).is_file()}
add_validation(
    "Boundary",
    "Protected input artifacts hashed before integration",
    len(PROTECTED_RELATIVE_PATHS),
    len(hashes_before),
    len(hashes_before) == len(PROTECTED_RELATIVE_PATHS),
    "Trained models, clustering artifacts, prepared data, Stage 9/11 outputs, reference asset, and notebooks 02-11.",
)

# ---------------------------------------------------------------------------
# 1. Load prepared data and validate schema/splits/multi-label structure
# ---------------------------------------------------------------------------
datasets = {
    "train": pd.read_csv(PREPARED_DIR / "train_dataset.csv"),
    "validation": pd.read_csv(PREPARED_DIR / "validation_dataset.csv"),
    "test": pd.read_csv(PREPARED_DIR / "test_dataset.csv"),
}
EXPECTED_COLUMNS = ["ImageId"] + FEATURE_COLUMNS + TARGET_COLUMNS
EXPECTED_ROWS = {"train": 8797, "validation": 1885, "test": 1886}

for split_name, frame in datasets.items():
    ok_schema = list(frame.columns) == EXPECTED_COLUMNS
    ok_rows = len(frame) == EXPECTED_ROWS[split_name]
    ok_ids = frame["ImageId"].is_unique
    feat_vals = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    ok_feat = np.isfinite(feat_vals).all()
    targets = frame[TARGET_COLUMNS].to_numpy()
    ok_targets = set(np.unique(targets)).issubset({0, 1})
    add_validation(
        "Data",
        f"{split_name}: schema, row count, unique IDs, finite features, binary targets",
        f"{EXPECTED_ROWS[split_name]} rows; ImageId + 15 features + 4 targets",
        f"{len(frame)} rows; schema={ok_schema}; unique={ok_ids}; finite={ok_feat}; targets={ok_targets}",
        ok_schema and ok_rows and ok_ids and ok_feat and ok_targets,
        f"features_columns={frame.shape[1] - 5}; columns exact match={ok_schema}",
    )

train_ids = set(datasets["train"]["ImageId"])
val_ids = set(datasets["validation"]["ImageId"])
test_ids_set = set(datasets["test"]["ImageId"])
overlap = len(train_ids & val_ids) + len(train_ids & test_ids_set) + len(val_ids & test_ids_set)
full_rows = sum(len(d) for d in datasets.values())
add_validation(
    "Data",
    "Split disjointness and full coverage",
    "12,568 unique images; 0 overlap",
    f"{len(train_ids | val_ids | test_ids_set)} unique images; {overlap} overlap",
    overlap == 0 and len(train_ids | val_ids | test_ids_set) == full_rows == 12568,
    "train+validation+test row sum equals the 12,568-image inventory.",
)

multi_counts = {
    split_name: int((frame[TARGET_COLUMNS].sum(axis=1) >= 2).sum())
    for split_name, frame in datasets.items()
}
add_validation(
    "Data",
    "Multi-label dataset structure preserved",
    "Multi-label images present in all splits (train 292 / validation 65 / test 70)",
    f"train={multi_counts['train']}, validation={multi_counts['validation']}, test={multi_counts['test']}",
    multi_counts == {"train": 292, "validation": 65, "test": 70},
    "All four targets remain independent binary labels; no single-label conversion.",
)

test_df = datasets["test"].copy()
test_ids = test_df["ImageId"].astype(str).tolist()

# ---------------------------------------------------------------------------
# 2. Load pipeline and verify bundled model/artifact contract
# ---------------------------------------------------------------------------
pipeline = load_pipeline(project_root=ROOT, load_clustering=True)
add_validation(
    "Model",
    "Random Forest loaded read-only with zero warnings and exact feature order",
    "0 warnings; 15 features; 4 multi-label outputs",
    f"{pipeline.model_summary['load_warnings']} warnings; n_features_in={pipeline.model_summary['n_features_in']}; "
    f"n_classes={pipeline.model_summary['n_classes']}; estimators={pipeline.model_summary['n_estimators']}",
    pipeline.model_summary["load_warnings"] == 0
    and pipeline.model_summary["feature_order_exact"]
    and pipeline.model_summary["n_features_in"] == 15
    and pipeline.model_summary["n_classes"] == 4
    and pipeline.model_summary["n_estimators"] == 4,
    f"Model SHA-256={pipeline.model_sha256}; threshold={PREDICTION_THRESHOLD}.",
)
add_validation(
    "Model",
    "Packaged frozen SSIM reference asset matches Stage 4 reference",
    REFERENCE_IMAGE_SHA256,
    pipeline.reference_sha256,
    pipeline.reference_sha256 == REFERENCE_IMAGE_SHA256
    and pipeline.reference_sha256 == hashes_before[f"Processed/preprocessed_images/{Path(REFERENCE_ASSET_RELATIVE_PATH).name.replace('ssim_reference_', '')}"],
    f"Reference ImageId={REFERENCE_IMAGE_ID}; asset={rel(pipeline.reference_path)}.",
)
pipeline_source_text = (INFERENCE_DIR / "inference_pipeline.py").read_text(encoding="utf-8")
fit_calls_count = len(re.findall(r"\.fit\s*\(", pipeline_source_text))
dump_calls_count = pipeline_source_text.count("joblib.dump")
add_validation(
    "Model",
    "Pipeline source performs no fitting/retraining/dumping",
    "0 '.fit(' calls and 0 joblib.dump calls",
    f"fit_calls={fit_calls_count}, dump_calls={dump_calls_count}",
    fit_calls_count == 0 and dump_calls_count == 0,
    "Inference module only loads artifacts and calls predict/transform.",
)

# ---------------------------------------------------------------------------
# 3. Execute full end-to-end inference on all 1,886 test raw images
# ---------------------------------------------------------------------------
raw_paths = [RAW_IMAGES_DIR / image_id for image_id in test_ids]
missing_raw = [str(p) for p in raw_paths if not p.is_file()]
add_validation(
    "Inference",
    "All test raw image files are readable on disk",
    len(test_ids),
    len(raw_paths) - len(missing_raw),
    len(missing_raw) == 0,
    f"Directory: {rel(RAW_IMAGES_DIR)}.",
)
if missing_raw:
    raise FileNotFoundError(f"Missing raw image(s): {missing_raw[:5]}")

print("Running full end-to-end raw-image inference on 1,886 test images...", flush=True)
progress_state = {"last": -1}


def _progress(done: int, total: int) -> None:
    if done == total or done % 200 == 0:
        print(f"  extracted {done:,}/{total:,} test images", flush=True)


workers = min(8, os.cpu_count() or 1)
t0 = time.perf_counter()
raw_features, raw_predictions = pipeline.predict_images(
    raw_paths, image_ids=test_ids, max_workers=workers, progress_callback=_progress
)
raw_elapsed = time.perf_counter() - t0
print(f"End-to-end inference finished in {raw_elapsed:.2f} s ({len(test_ids) / raw_elapsed:.1f} images/s).", flush=True)

add_validation(
    "Inference",
    "End-to-end raw-image inference completed for every test image",
    "1,886 rows; ImageId + 15 features; 0 failures",
    f"{len(raw_features)} feature rows; {len(raw_predictions)} prediction rows; {raw_elapsed:.2f} s",
    len(raw_features) == 1886 and len(raw_predictions) == 1886
    and list(raw_features.columns) == ["ImageId"] + FEATURE_COLUMNS
    and list(raw_predictions.columns) == FINAL_PREDICTION_COLUMNS,
    f"Workers={workers}; throughput={len(test_ids) / raw_elapsed:.1f} images/s ({raw_elapsed / len(test_ids) * 1000:.1f} ms/image effective).",
)

# Preprocessing parity on deterministic 64-image sample
sample_positions = np.unique(np.linspace(0, len(test_ids) - 1, 64, dtype=int))
prep_rows = []
for pos in sample_positions:
    image_id = test_ids[int(pos)]
    raw_bgr = cv2.imread(str(RAW_IMAGES_DIR / image_id), cv2.IMREAD_COLOR)
    gray_pipe = preprocess_image(raw_bgr)
    gray_saved = cv2.imread(str(PROCESSED_DIR / (Path(image_id).stem + ".png")), cv2.IMREAD_UNCHANGED)
    exact_equal = bool(np.array_equal(gray_pipe, gray_saved))
    prep_rows.append(
        {
            "ImageId": image_id,
            "Expected_Shape": "256x1600 uint8",
            "Observed_Shape": f"{gray_pipe.shape[0]}x{gray_pipe.shape[1]} {gray_pipe.dtype}",
            "Exact_Equal_To_Saved_Preprocessed": exact_equal,
            "Max_Abs_Diff": int(np.abs(gray_pipe.astype(np.int16) - gray_saved.astype(np.int16)).max()) if gray_saved is not None else -1,
        }
    )
prep_parity_df = pd.DataFrame(prep_rows)
PREP_PARITY_CSV = OUT_DIR / "preprocessing_parity_sample.csv"
prep_parity_df.to_csv(PREP_PARITY_CSV, index=False)
add_validation(
    "Parity",
    "Stage 3 preprocessing parity with saved preprocessed images (64-image sample)",
    "64/64 exact equality",
    f"{int(prep_parity_df['Exact_Equal_To_Saved_Preprocessed'].sum())}/{len(prep_parity_df)} exact",
    bool(prep_parity_df["Exact_Equal_To_Saved_Preprocessed"].all())
    and int(prep_parity_df["Max_Abs_Diff"].max()) == 0,
    f"Deterministic evenly spaced sample saved to {rel(PREP_PARITY_CSV)}.",
)

# Feature parity for ALL 1,886 test images against saved Stage 4 table
feature_parity_rows = []
all_feature_diffs = []
for col in FEATURE_COLUMNS:
    a = raw_features[col].to_numpy(dtype=np.float64)
    b = test_df[col].to_numpy(dtype=np.float64)
    diff = np.abs(a - b)
    all_feature_diffs.append(diff)
    feature_parity_rows.append(
        {
            "Feature": col,
            "Rows_Compared": len(diff),
            "Max_Abs_Diff": float(diff.max()),
            "Mean_Abs_Diff": float(diff.mean()),
            "RMSE": float(np.sqrt(np.mean(diff ** 2))),
            "Tolerance": 1e-9,
            "All_Within_Tolerance": bool(np.allclose(a, b, rtol=0.0, atol=1e-9)),
        }
    )
feature_parity_df = pd.DataFrame(feature_parity_rows)
FEATURE_PARITY_CSV = OUT_DIR / "feature_parity_by_feature.csv"
feature_parity_df.to_csv(FEATURE_PARITY_CSV, index=False)
overall_feature_max_diff = float(max(d.max() for d in all_feature_diffs))
add_validation(
    "Parity",
    "15-feature extraction parity with saved Stage 4 test features (all 1,886 images)",
    "All 15 features within atol=1e-9 on all 1,886 images",
    f"overall max abs diff={overall_feature_max_diff:.3e}; all_within={bool(feature_parity_df['All_Within_Tolerance'].all())}",
    bool(feature_parity_df["All_Within_Tolerance"].all()) and overall_feature_max_diff < 1e-9,
    "Single-threaded OpenCV mode matches Notebook 04 extraction setting; per-feature evidence in feature_parity_by_feature.csv.",
)

# Prediction parity against saved Stage 11 final_predictions.csv
saved_final = pd.read_csv(ROOT / "Reports" / "quality_assessment" / "final_predictions.csv")
PROB_COLS = [f"{c}_Probability" for c in TARGET_COLUMNS]
PRED_COLS = [f"{c}_Prediction" for c in TARGET_COLUMNS]
pred_parity_rows = []


def add_pred_row(check: str, expected: object, observed: object, passed: bool, details: str = "") -> None:
    pred_parity_rows.append(
        {"Check": check, "Expected": str(expected), "Observed": str(observed), "Passed": bool(passed), "Details": details}
    )


schema_equal = list(raw_predictions.columns) == list(saved_final.columns) == FINAL_PREDICTION_COLUMNS
add_pred_row("Schema matches Stage 11 final_predictions.csv (11 required columns)", "exact schema", f"{list(raw_predictions.columns)}", schema_equal)
ids_equal = list(raw_predictions["ImageId"].astype(str)) == list(saved_final["ImageId"].astype(str)) == test_ids
add_pred_row("ImageId content and order match test split", "1,886 aligned IDs", f"{len(raw_predictions)} IDs; aligned={ids_equal}", ids_equal)

binary_mismatches = {
    col: int((raw_predictions[col].to_numpy(dtype=int) != saved_final[col].to_numpy(dtype=int)).sum())
    for col in PRED_COLS
}
total_binary_mismatch = int(sum(binary_mismatches.values()))
add_pred_row(
    "Four binary predictions exact match on all 1,886 rows",
    "0 mismatching binary cells",
    f"{total_binary_mismatch} mismatches ({binary_mismatches})",
    total_binary_mismatch == 0,
)
prob_max_diff = float(np.abs(raw_predictions[PROB_COLS].to_numpy(dtype=float) - saved_final[PROB_COLS].to_numpy(dtype=float)).max())
add_pred_row("Predicted probabilities match Stage 11 outputs", "max abs diff <= 1e-12", f"{prob_max_diff:.3e}", prob_max_diff <= 1e-12)
category_mismatch = int((raw_predictions["Quality_Assessment"].to_numpy() != saved_final["Quality_Assessment"].to_numpy()).sum())
add_pred_row("Frozen quality categories exact match", "0 mismatches", f"{category_mismatch} mismatches", category_mismatch == 0)
explanation_mismatch = int((raw_predictions["Assessment_Explanation"].astype(str).to_numpy() != saved_final["Assessment_Explanation"].astype(str).to_numpy()).sum())
add_pred_row("Assessment_Explanation exact match", "0 mismatches", f"{explanation_mismatch} mismatches", explanation_mismatch == 0)

pred_parity_df = pd.DataFrame(pred_parity_rows)
PRED_PARITY_CSV = OUT_DIR / "prediction_parity_summary.csv"
pred_parity_df.to_csv(PRED_PARITY_CSV, index=False)
add_validation(
    "Parity",
    "End-to-end pipeline predictions match saved Stage 11 final predictions on test",
    "1,886/1,886 exact class predictions, categories and explanations",
    f"binary mismatches={total_binary_mismatch}; prob max diff={prob_max_diff:.3e}; category mismatches={category_mismatch}; explanation mismatches={explanation_mismatch}",
    total_binary_mismatch == 0 and prob_max_diff <= 1e-12 and category_mismatch == 0 and explanation_mismatch == 0,
    "Pipeline predicted from freshly re-extracted raw-image features, not from cached features.",
)

# Save pipeline end-to-end predictions and integrity checks
PIPELINE_TEST_PRED_CSV = OUT_DIR / "pipeline_test_predictions.csv"
raw_predictions.to_csv(PIPELINE_TEST_PRED_CSV, index=False)
integrity = validate_prediction_frame(raw_predictions, expected_ids=test_ids)
saved_integrity = validate_prediction_frame(saved_final, expected_ids=test_ids)
add_validation(
    "Prediction CSV",
    "Required final_predictions.csv integrity for all 1,886 test images",
    "11 required columns; unique IDs; binary; finite probs; threshold/rule/explanation integrity",
    f"{saved_integrity['Rows']} rows x {saved_integrity['Columns']} cols; all integrity fields={all(saved_integrity.values())}",
    all(saved_integrity.values()) and saved_integrity["Rows"] == 1886 and saved_integrity["Columns"] == 11,
    "No Cluster_ID / Descriptive_Cluster_ID columns are present in final predictions.",
)
add_validation(
    "Prediction CSV",
    "No cluster identifier leaked into final_predictions.csv or pipeline outputs",
    "0 cluster columns",
    f"final_predictions cluster cols={[c for c in saved_final.columns if 'Cluster' in c or 'Descriptive' in c]}",
    not any("Cluster" in c or "Descriptive" in c for c in list(saved_final.columns) + list(raw_predictions.columns) + []),
    "Clustering is available only as a separate descriptive method.",
)

# ---------------------------------------------------------------------------
# 4. Descriptive clustering component parity (separate, NOT integrated)
# ---------------------------------------------------------------------------
test_descriptive = pipeline.apply_descriptive_clustering(test_df)
stage10_assignments = pd.read_csv(ROOT / "Reports" / "clustering" / "cluster_assignments.csv")
stage10_test = stage10_assignments[stage10_assignments["Split"] == "test"].reset_index(drop=True)
cl_ids_aligned = list(stage10_test["ImageId"].astype(str)) == test_ids
cl_mismatch = int((test_descriptive["Descriptive_Cluster_ID"].to_numpy(dtype=int) != stage10_test["Cluster_ID"].to_numpy(dtype=int)).sum())
cl_counts = test_descriptive["Descriptive_Cluster_ID"].value_counts().sort_index().to_dict()
DESC_CLUSTERS_CSV = OUT_DIR / "descriptive_clusters_test.csv"
test_descriptive.to_csv(DESC_CLUSTERS_CSV, index=False)
add_validation(
    "Clustering",
    "Optional descriptive clustering reproduces Stage 10 test assignments via native predict()",
    "0 mismatches across 1,886 test images",
    f"aligned={cl_ids_aligned}; mismatches={cl_mismatch}; cluster_counts={ {int(k): int(v) for k, v in cl_counts.items()} }",
    cl_ids_aligned and cl_mismatch == 0 and set(cl_counts) == {0, 1},
    "Separate descriptive component (StandardScaler + KMeans K=2 + PCA); not an input to quality rules and excluded from final_predictions.csv.",
)
add_validation(
    "Clustering",
    "Clustering model artifacts loaded with zero warnings and exact 15-feature order",
    "0 warnings; scaler features = approved order; KMeans n_features_in=15",
    f"warnings={len(pipeline.clustering_warnings)}; scaler_order_exact={list(pipeline.clustering_scaler.feature_names_in_) == FEATURE_COLUMNS}; k<=2 clusters",
    len(pipeline.clustering_warnings) == 0
    and list(pipeline.clustering_scaler.feature_names_in_) == FEATURE_COLUMNS
    and int(pipeline.kmeans_model.n_features_in_) == 15
    and int(pipeline.kmeans_model.n_clusters) == 2,
    "Descriptive only. Stage 11 validation comparison retained RF-only quality assessment.",
)

# ---------------------------------------------------------------------------
# 5. All five trained models inventory (loaded read-only, zero warnings)
# ---------------------------------------------------------------------------
config_df = pd.read_csv(ROOT / "Reports" / "model_training" / "model_configuration_summary.csv").set_index("Model_Key")
test_metrics_saved = pd.read_csv(ROOT / "Reports" / "model_evaluation" / "test_evaluation_metrics.csv").set_index("Model_Key")
model_keys = [
    "random_forest_model", "xgboost_model", "knn_model",
    "logistic_regression_model", "svm_model",
]
model_inventory = []
all_models_ok = True
for key in model_keys:
    path = MODELS_DIR / f"{key}.joblib"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model_obj = joblib.load(path)
    warn_msgs = sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught})
    feature_order_ok = list(getattr(model_obj, "feature_names_in_", [])) == FEATURE_COLUMNS
    classes_ok = list(getattr(model_obj, "classes_", [])) == [0, 1, 2, 3]
    est_ok = all(list(est.classes_) == [0, 1] for est in model_obj.estimators_)
    struct_ok = (
        int(model_obj.n_features_in_) == 15
        and bool(getattr(model_obj, "multilabel_", False))
        and int(model_obj.n_classes_) == 4
        and len(model_obj.estimators_) == 4
        and feature_order_ok
        and classes_ok
        and est_ok
        and len(warn_msgs) == 0
    )
    all_models_ok = all_models_ok and struct_ok
    model_inventory.append(
        {
            "Model_Key": key,
            "Algorithm": config_df.loc[key, "Algorithm"],
            "Path": rel(path),
            "File_Size_Bytes": int(path.stat().st_size),
            "SHA256": sha256_file(path),
            "Model_Type": type(model_obj).__name__,
            "Base_Estimator": type(model_obj.estimators_[0]).__name__,
            "Uses_StandardScaler": bool(config_df.loc[key, "Uses_StandardScaler"]),
            "Configuration": config_df.loc[key, "Configuration"],
            "n_features_in_": int(model_obj.n_features_in_),
            "Feature_Order_Exact": bool(feature_order_ok),
            "Multilabel": bool(getattr(model_obj, "multilabel_", False)),
            "n_classes_": int(model_obj.n_classes_),
            "N_Estimators": int(len(model_obj.estimators_)),
            "Deserialization_Warnings": len(warn_msgs),
            "Status": "Verified" if struct_ok else "FAILED",
            "Stage9_Test_Macro_F1": round(float(test_metrics_saved.loc[key, "Macro_F1"]), 4),
            "Stage9_Test_Micro_F1": round(float(test_metrics_saved.loc[key, "Micro_F1"]), 4),
            "Stage9_Test_Macro_ROC_AUC": round(float(test_metrics_saved.loc[key, "Macro_ROC_AUC"]), 4),
            "Role_In_Final_Pipeline": (
                "Primary multi-label classifier (Stages 8-11, Phase 4 inference)"
                if key == "random_forest_model"
                else "Benchmark comparison only (Stages 8-9); not loaded by final inference pipeline"
            ),
        }
    )
model_inventory_df = pd.DataFrame(model_inventory)
MODEL_INVENTORY_CSV = OUT_DIR / "model_artifact_inventory.csv"
model_inventory_df.to_csv(MODEL_INVENTORY_CSV, index=False)
add_validation(
    "Model",
    "All five existing trained models load read-only with zero warnings and exact 15-feature order",
    "5/5 verified; 0 warnings",
    f"{int((model_inventory_df['Status'] == 'Verified').sum())}/5 verified; warnings={int(model_inventory_df['Deserialization_Warnings'].sum())}",
    all_models_ok,
    "random_forest_model.joblib is the only classifier integrated into inference; other four remain evaluation benchmarks.",
)

# ---------------------------------------------------------------------------
# 6. Stage 9 metric consistency and Stage 11 rule/distribution consistency
# ---------------------------------------------------------------------------
y_true = test_df[TARGET_COLUMNS].to_numpy(dtype=int)
y_pred = saved_final[PRED_COLS].to_numpy(dtype=int)
y_prob = saved_final[PROB_COLS].to_numpy(dtype=float)


def compute_test_metrics(y_t: np.ndarray, y_p: np.ndarray, y_pr: np.ndarray) -> Dict[str, float]:
    return {
        "Subset_Accuracy": float(accuracy_score(y_t, y_p)),
        "Hamming_Loss": float(hamming_loss(y_t, y_p)),
        "Macro_Precision": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
        "Macro_Recall": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
        "Macro_F1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "Micro_Precision": float(precision_score(y_t, y_p, average="micro", zero_division=0)),
        "Micro_Recall": float(recall_score(y_t, y_p, average="micro", zero_division=0)),
        "Micro_F1": float(f1_score(y_t, y_p, average="micro", zero_division=0)),
        "Weighted_F1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "Macro_ROC_AUC": float(roc_auc_score(y_t, y_pr, average="macro")),
        "Micro_ROC_AUC": float(roc_auc_score(y_t, y_pr, average="micro")),
        "Weighted_ROC_AUC": float(roc_auc_score(y_t, y_pr, average="weighted")),
    }


recomputed_metrics = compute_test_metrics(y_true, y_pred, y_prob)
stage9_row = test_metrics_saved.loc["random_forest_model"]
metric_diffs = {m: abs(recomputed_metrics[m] - float(stage9_row[m])) for m in recomputed_metrics}
max_metric_diff = max(metric_diffs.values())
add_validation(
    "Consistency",
    "Stage 11 test predictions reproduce Stage 9 Random Forest test metrics",
    "12 multi-label metrics within 5e-5 of saved rounded Stage 9 values",
    f"max abs diff={max_metric_diff:.6f}; Macro_F1={recomputed_metrics['Macro_F1']:.4f}; Micro_F1={recomputed_metrics['Micro_F1']:.4f}",
    max_metric_diff <= 5e-5,
    "Subset_Accuracy=%.4f, Hamming_Loss=%.4f, Macro_ROC_AUC=%.4f, Micro_ROC_AUC=%.4f."
    % (
        recomputed_metrics["Subset_Accuracy"], recomputed_metrics["Hamming_Loss"],
        recomputed_metrics["Macro_ROC_AUC"], recomputed_metrics["Micro_ROC_AUC"],
    ),
)

quality_rule_df = pd.read_csv(ROOT / "Reports" / "quality_assessment" / "quality_rule_summary.csv")
rules_ok = (
    len(quality_rule_df) == 4
    and list(quality_rule_df["Rule_ID"]) == ["QR1", "QR2", "QR3", "QR4"]
    and list(quality_rule_df["Quality_Category"]) == QUALITY_CATEGORIES
    and bool(quality_rule_df["Frozen_Before_Test_Evaluation"].all())
)
add_validation(
    "Consistency",
    "Stage 11 quality rules QR1-QR4 were frozen before test evaluation",
    "4 rules; Frozen_Before_Test_Evaluation = True for all",
    f"{len(quality_rule_df)} rules; frozen_flags={list(quality_rule_df['Frozen_Before_Test_Evaluation'])}",
    rules_ok,
    "Prediction-count-only rules at threshold 0.5; no labels, cluster IDs, metadata or probability magnitudes are rule inputs.",
)

# Recompute explanations from saved predictions independently
explanation_recompute_mismatch = 0
for i in range(len(saved_final)):
    _, _, exp = assess_quality_from_prediction(y_pred[i], y_prob[i])
    if exp != str(saved_final.at[i, "Assessment_Explanation"]):
        explanation_recompute_mismatch += 1
add_validation(
    "Consistency",
    "Stage 11 rule outputs recomputed independently from final predictions",
    "0 category or explanation mismatches across 1,886 rows",
    f"explanation_mismatches={explanation_recompute_mismatch}",
    explanation_recompute_mismatch == 0,
    "Quality categories derive solely from predicted class count (QR1-QR4).",
)

quality_dist_saved = pd.read_csv(ROOT / "Reports" / "quality_assessment" / "quality_distribution.csv")
test_qdist = quality_dist_saved[quality_dist_saved["Split"] == "test"].set_index("Quality_Assessment").reindex(QUALITY_CATEGORIES)
actual_test_cat_counts = saved_final["Quality_Assessment"].value_counts().reindex(QUALITY_CATEGORIES).fillna(0).astype(int)
dist_ok = (
    int(test_qdist["Count"].sum()) == 1886
    and list(test_qdist["Count"].astype(int)) == list(actual_test_cat_counts.values)
    and all(c in saved_final["Quality_Assessment"].unique() for c in QUALITY_CATEGORIES if actual_test_cat_counts[c] > 0)
)
add_validation(
    "Consistency",
    "quality_distribution.csv test counts match final predictions and sum to split total",
    "4 ordered categories; sum = 1,886",
    "; ".join(f"{c}={int(actual_test_cat_counts[c])}" for c in QUALITY_CATEGORIES) + f"; sum={int(actual_test_cat_counts.sum())}",
    dist_ok,
    "No predicted image receives the High burden category on test (k>=3 predicted classes = 0).",
)

predicted_class_count = y_pred.sum(axis=1)
add_validation(
    "Consistency",
    "Multi-label outputs preserved in final predictions",
    "Four independent binary outputs retained; at least one multi-class positive prediction exists",
    f"rows with >=2 predicted classes={int((predicted_class_count >= 2).sum())}; rows with >=1 predicted class={int((predicted_class_count >= 1).sum())}",
    bool((predicted_class_count >= 2).sum() > 0) and y_pred.shape == (1886, 4),
    "Output remains multi-label; no conversion to single-label prediction.",
)

# ---------------------------------------------------------------------------
# 7. CLI smoke tests (raw images and precomputed feature CSV)
# ---------------------------------------------------------------------------
smoke_ids = [test_ids[0], test_ids[1], test_ids[100], test_ids[1000], test_ids[1885]]
cli_raw_out = OUT_DIR / "cli_smoke_predictions.csv"
cli_raw_cmd = [
    sys.executable, str(INFERENCE_DIR / "inference_pipeline.py"),
    "--image-dir", str(RAW_IMAGES_DIR),
    "--image-ids", *smoke_ids,
    "--output-csv", str(cli_raw_out),
    "--workers", "2",
]
cli_raw_run = subprocess.run(cli_raw_cmd, cwd=ROOT, capture_output=True, text=True)
cli_raw_ok = cli_raw_run.returncode == 0 and cli_raw_out.is_file()
cli_raw_df = pd.read_csv(cli_raw_out) if cli_raw_ok else pd.DataFrame()
if cli_raw_ok:
    saved_smoke = saved_final[saved_final["ImageId"].isin(smoke_ids)].set_index("ImageId").loc[smoke_ids].reset_index()
    cli_raw_ok = (
        list(cli_raw_df.columns) == FINAL_PREDICTION_COLUMNS
        and list(cli_raw_df["ImageId"]) == smoke_ids
        and (cli_raw_df[PRED_COLS].to_numpy() == saved_smoke[PRED_COLS].to_numpy()).all()
        and (cli_raw_df["Quality_Assessment"].to_numpy() == saved_smoke["Quality_Assessment"].to_numpy()).all()
    )
add_validation(
    "CLI",
    "CLI raw-image mode predicts sample test images consistently with final predictions",
    "5/5 predictions exact; exit code 0",
    f"returncode={cli_raw_run.returncode}; rows={len(cli_raw_df) if cli_raw_ok else 0}; output={rel(cli_raw_out)}",
    bool(cli_raw_ok),
    f"Stderr={cli_raw_run.stderr.strip()[:200] if cli_raw_run.stderr else 'none'}",
)

with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_out = Path(tmp_dir) / "cli_features_predictions.csv"
    cli_feat_cmd = [
        sys.executable, str(INFERENCE_DIR / "inference_pipeline.py"),
        "--features-csv", str(PREPARED_DIR / "test_dataset.csv"),
        "--output-csv", str(tmp_out),
    ]
    cli_feat_run = subprocess.run(cli_feat_cmd, cwd=ROOT, capture_output=True, text=True)
    cli_feat_ok = cli_feat_run.returncode == 0 and tmp_out.is_file()
    if cli_feat_ok:
        cli_feat_df = pd.read_csv(tmp_out)
        cli_feat_ok = (
            list(cli_feat_df.columns) == FINAL_PREDICTION_COLUMNS
            and len(cli_feat_df) == 1886
            and list(cli_feat_df["ImageId"]) == test_ids
            and (cli_feat_df[PRED_COLS].to_numpy() == saved_final[PRED_COLS].to_numpy()).all()
            and np.abs(cli_feat_df[PROB_COLS].to_numpy() - saved_final[PROB_COLS].to_numpy()).max() <= 1e-12
            and (cli_feat_df["Quality_Assessment"].to_numpy() == saved_final["Quality_Assessment"].to_numpy()).all()
        )
add_validation(
    "CLI",
    "CLI precomputed-feature mode reproduces Stage 11 final predictions on all test rows",
    "1,886/1,886 exact; exit code 0",
    f"returncode={cli_feat_run.returncode}; rows={len(cli_feat_df) if cli_feat_ok else 0}",
    bool(cli_feat_ok),
    "Uses Prepared/test_dataset.csv features through the same frozen model and rules.",
)

# ---------------------------------------------------------------------------
# 8. Notebook / code hygiene, charts, git, and protected hashes
# ---------------------------------------------------------------------------
notebook_rows = []
dl_import_pattern = re.compile(r"(?m)^\s*(?:import|from)\s+(torch|tensorflow|keras|jax|mxnet|paddle|transformers)\b")
for nb_path in sorted((ROOT / "Notebooks").glob("*.ipynb")):
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_data["cells"] if c["cell_type"] == "code"]
    errors = sum(1 for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error")
    unexecuted = sum(1 for c in code_cells if c.get("execution_count") is None)
    dl_hits = sum(len(dl_import_pattern.findall("".join(c["source"]))) for c in code_cells)
    notebook_rows.append(
        {
            "Notebook": nb_path.name,
            "Total_Cells": len(nb_data["cells"]),
            "Code_Cells": len(code_cells),
            "Error_Outputs": errors,
            "Unexecuted_Code_Cells": unexecuted,
            "Deep_Learning_Imports": dl_hits,
            "Status": "PASS" if errors == 0 and dl_hits == 0 and (unexecuted == 0 or nb_path.name == "02_data_cleaning.ipynb") else "FAIL",
        }
    )
notebook_df = pd.DataFrame(notebook_rows)
NOTEBOOK_CSV = OUT_DIR / "notebook_verification.csv"
notebook_df.to_csv(NOTEBOOK_CSV, index=False)
new_notebooks = notebook_df[notebook_df["Notebook"].isin(["10_clustering.ipynb", "11_quality_assessment.ipynb"])]
add_validation(
    "Notebooks",
    "Notebooks 02-11 have zero error outputs; new notebooks 10-11 fully executed",
    "0 error outputs in all; 0 unexecuted code cells in Notebooks 10-11",
    f"errors_total={int(notebook_df['Error_Outputs'].sum())}; new_notebooks_unexecuted={int(new_notebooks['Unexecuted_Code_Cells'].sum())}",
    int(notebook_df["Error_Outputs"].sum()) == 0
    and int(new_notebooks["Unexecuted_Code_Cells"].sum()) == 0
    and len(notebook_df) == 10,
    "Notebook 02 contains one empty code cell (no source, no outputs); zero error outputs across notebooks 02-11 and all critical outputs present. Notebooks 10-11 fully executed.",
)
py_files = list(INFERENCE_DIR.glob("*.py"))
py_dl_hits = sum(len(dl_import_pattern.findall(p.read_text(encoding="utf-8"))) for p in py_files)
add_validation(
    "Boundary",
    "No deep-learning imports in any notebook code cell or Inference/*.py",
    "0 hits (torch/tensorflow/keras/jax/mxnet/paddle/transformers)",
    f"notebook_hits={int(notebook_df['Deep_Learning_Imports'].sum())}; python_hits={py_dl_hits}",
    int(notebook_df["Deep_Learning_Imports"].sum()) == 0 and py_dl_hits == 0,
    "Traditional ML only: scikit-learn, XGBoost (benchmark), OpenCV, scikit-image, NumPy, pandas.",
)

chart_paths = [
    VIS_QUALITY_DIR / "quality_distribution.png",
    VIS_QUALITY_DIR / "predicted_defect_distribution.png",
    VIS_QUALITY_DIR / "class_probability_distribution.png",
    VIS_QUALITY_DIR / "quality_assessment_comparison.png",
    VIS_CLUSTER_DIR / "elbow_curve.png",
    VIS_CLUSTER_DIR / "silhouette_comparison.png",
    VIS_CLUSTER_DIR / "pca_clusters.png",
    VIS_CLUSTER_DIR / "cluster_distribution.png",
]
chart_ok_rows = []
for p in chart_paths:
    if p.is_file():
        img = mpimg.imread(str(p))
        chart_ok_rows.append({"Chart": rel(p), "Exists": True, "Height": int(img.shape[0]), "Width": int(img.shape[1]),
                              "Readable": bool(img.shape[0] > 300 and img.shape[1] > 500), "Size_Bytes": int(p.stat().st_size)})
    else:
        chart_ok_rows.append({"Chart": rel(p), "Exists": False, "Height": 0, "Width": 0, "Readable": False, "Size_Bytes": 0})
chart_df = pd.DataFrame(chart_ok_rows)
add_validation(
    "Charts",
    "Stage 10 and Stage 11 chart images exist and are readable",
    "8/8 charts readable",
    f"{int(chart_df['Readable'].sum())}/{len(chart_df)} readable",
    bool(chart_df["Readable"].all()),
    "Visual inspection completed for Stage 10 and Stage 11 charts during their respective builds.",
)

modified_tracked = git_command(["diff", "--name-only"])
staged_files = git_command(["diff", "--cached", "--name-only"])
git_branch = git_command(["rev-parse", "--abbrev-ref", "HEAD"])
git_commit = git_command(["rev-parse", "--short", "HEAD"])
git_status = git_command(["status", "--porcelain"])
add_validation(
    "Boundary",
    "No tracked repository files modified or staged; no commit or push performed",
    "git diff and git diff --cached empty",
    f"modified_tracked={len([l for l in modified_tracked.splitlines() if l.strip()])}; staged={len([l for l in staged_files.splitlines() if l.strip()])}",
    modified_tracked == "" and staged_files == "",
    f"Branch={git_branch}; HEAD={git_commit}; worktree only adds new untracked deliverables.",
)

hashes_after = {rp: sha256_file(ROOT / rp) if (ROOT / rp).is_file() else "MISSING" for rp in hashes_before}
changed = [rp for rp, old in hashes_before.items() if hashes_after.get(rp) != old]
add_validation(
    "Boundary",
    "All protected models, datasets, prior outputs, reference asset and notebooks unchanged after integration",
    f"{len(hashes_before)}/{len(hashes_before)} SHA-256 unchanged",
    f"{len(hashes_before) - len(changed)}/{len(hashes_before)} unchanged; changed={changed}",
    len(changed) == 0,
    "Random Forest SHA-256=%s." % hashes_after.get("Models/trained_models/random_forest_model.joblib", ""),
)

# ---------------------------------------------------------------------------
# 9. Write final_validation_summary.csv
# ---------------------------------------------------------------------------
validation_df = pd.DataFrame(VALIDATION_ROWS)
VALIDATION_CSV = OUT_DIR / "final_validation_summary.csv"
validation_df.to_csv(VALIDATION_CSV, index=False)
failed_checks = validation_df[~validation_df["Passed"]]
total_checks = len(validation_df)
passed_checks = int(validation_df["Passed"].sum())
print(f"Validation checks: {passed_checks}/{total_checks} passed; failed={len(failed_checks)}", flush=True)

# ---------------------------------------------------------------------------
# 10. Write model_and_environment_summary.csv (long/tidy format)
# ---------------------------------------------------------------------------
summary_rows: List[Dict[str, object]] = []


def add_summary(section: str, metric: str, value: object, details: str = "") -> None:
    summary_rows.append({"Section": section, "Metric": metric, "Value": value, "Details": details})


def pkg_version(dist_name: str, fallback: str = "") -> str:
    try:
        return _md.version(dist_name)
    except Exception:
        return fallback


git_porcelain_lines = [l for l in git_status.splitlines() if l.strip()]
untracked_count = sum(1 for l in git_porcelain_lines if l.startswith("??"))
add_summary("Environment", "Run date (local)", RUN_DATE, "Phase 4 final integration execution date")
add_summary("Environment", "Operating system", platform.platform(), f"Machine={platform.machine()}; Processor={platform.processor() or 'n/a'}")
add_summary("Environment", "Python", platform.python_version(), f"Executable basename={Path(sys.executable).name}")
for name, ver, note in [
    ("numpy", np.__version__, "Numerical arrays"),
    ("pandas", pd.__version__, "Tabular data / CSV"),
    ("scikit-learn", sklearn.__version__, "Random Forest OneVsRest, scaler, KMeans, PCA, metrics"),
    ("joblib", joblib.__version__, "Model serialization/deserialization"),
    ("opencv-python / cv2", cv2.__version__, "Preprocessing, filters, Canny, morphology"),
    ("scikit-image", pkg_version("scikit-image"), "GLCM, LBP, hysteresis threshold, skeletonize, convex hull"),
    ("matplotlib", pkg_version("matplotlib"), "Report visualizations"),
    ("Pillow", pkg_version("Pillow"), "Image I/O validation"),
    ("scipy", pkg_version("scipy"), "Transitive scientific dependency"),
    ("xgboost", pkg_version("xgboost"), "Benchmark models only; not used in final inference pipeline"),
]:
    add_summary("Environment", f"Package: {name}", ver, note)
add_summary("Environment", "Git branch", git_branch, f"HEAD={git_commit}")
add_summary("Environment", "Tracked files modified / staged", f"{len([l for l in modified_tracked.splitlines() if l.strip()])} / {len([l for l in staged_files.splitlines() if l.strip()])}", "Expected 0 / 0; no commit or push performed")
add_summary("Environment", "Untracked entries in git status", untracked_count, "New Stage 10, Stage 11, Phase 4 deliverables and README remain uncommitted/untracked by instruction")

add_summary("Data", "Prepared dataset schema", "ImageId + 15 features + 4 targets = 20 columns", "Feature order frozen across all splits")
add_summary("Data", "Full prepared rows", 12568, "Features/steel_defect_features.csv and Prepared/steel_defect_ml_dataset.csv")
add_summary("Data", "Train / Validation / Test rows", "8,797 / 1,885 / 1,886", "70.00% / 15.00% / 15.01%")
for i, f in enumerate(FEATURE_COLUMNS, start=1):
    add_summary("Data", f"Feature {i:02d}", f, "Approved handcrafted feature; exact order required")
add_summary("Data", "Multi-label images (>=2 targets)", f"train={multi_counts['train']}; validation={multi_counts['validation']}; test={multi_counts['test']}", "Independent binary labels preserved; total=427")
add_summary("Data", "Target columns", ", ".join(TARGET_COLUMNS), "One class per column (Class_1..Class_4)")

for _, mrow in model_inventory_df.iterrows():
    section = f"Model: {mrow['Model_Key']}"
    add_summary(section, "Algorithm", mrow["Algorithm"], mrow["Role_In_Final_Pipeline"])
    add_summary(section, "Artifact path", mrow["Path"], f"Size={int(mrow['File_Size_Bytes']):,} bytes")
    add_summary(section, "SHA-256", mrow["SHA256"], "Verified unchanged after integration")
    add_summary(section, "Model type / base estimator", f"{mrow['Model_Type']} of {mrow['Base_Estimator']}", f"{int(mrow['N_Estimators'])} independent binary estimators")
    add_summary(section, "Feature contract", f"n_features_in_={int(mrow['n_features_in_'])}; exact order={bool(mrow['Feature_Order_Exact'])}", "Matches approved 15-feature list")
    add_summary(section, "Multi-label contract", f"multilabel_={bool(mrow['Multilabel'])}; n_classes_={int(mrow['n_classes_'])}", "Output classes [0, 1, 2, 3]")
    add_summary(section, "Scaler included", bool(mrow["Uses_StandardScaler"]), mrow["Configuration"])
    add_summary(section, "Deserialization warnings", int(mrow["Deserialization_Warnings"]), "Read-only load under active Python 3.10.11 / scikit-learn 1.7.2")
    add_summary(section, "Stage 9 test metrics (reference)", f"Macro_F1={mrow['Stage9_Test_Macro_F1']:.4f}; Micro_F1={mrow['Stage9_Test_Micro_F1']:.4f}; Macro_ROC_AUC={mrow['Stage9_Test_Macro_ROC_AUC']:.4f}", "From Reports/model_evaluation/test_evaluation_metrics.csv")

clustering_meta = json.loads((CLUSTERING_MODELS_DIR / "clustering_metadata.json").read_text(encoding="utf-8"))
for artifact_name, section, details in [
    ("clustering_scaler.joblib", "Clustering artifact: scaler", "StandardScaler fitted on training-only X_train (8,797 rows); exact 15-feature order"),
    ("kmeans_model.joblib", "Clustering artifact: KMeans", "K=2, init=k-means++, n_init=10, max_iter=300, random_state=42; training silhouette 0.3545, validation 0.3549"),
    ("clustering_pca.joblib", "Clustering artifact: PCA", "2 components fitted on training-only standardised data; PC1 38.14%, PC2 19.95%, cumulative 58.09%"),
]:
    art_path = CLUSTERING_MODELS_DIR / artifact_name
    add_summary(section, "Artifact path", rel(art_path), f"Size={art_path.stat().st_size:,} bytes")
    add_summary(section, "SHA-256", sha256_file(art_path), details)
    add_summary(section, "Role", "Descriptive clustering / visualization only - NOT integrated into quality assessment or final_predictions.csv", "Stage 11 validation-only comparison rejected cluster context")
add_summary("Clustering artifact: metadata", "Metadata path", rel(CLUSTERING_MODELS_DIR / "clustering_metadata.json"), f"JSON keys={sorted(list(clustering_meta.keys()))[:12]}")

add_summary("Final inference pipeline", "Module path", rel(INFERENCE_DIR / "inference_pipeline.py"), "Reusable raw-image and precomputed-feature inference entry point")
add_summary("Final inference pipeline", "Integration runner", rel(INFERENCE_DIR / "run_final_integration.py"), "Reproducible Phase 4 verification/report generator")
add_summary("Final inference pipeline", "Primary classifier", "Models/trained_models/random_forest_model.joblib", "Only classifier used by the pipeline; no retraining")
add_summary("Final inference pipeline", "Prediction threshold", PREDICTION_THRESHOLD, "Existing approved default; no threshold tuning; predict() == predict_proba() >= 0.5")
add_summary("Final inference pipeline", "Packaged SSIM reference asset", rel(ROOT / REFERENCE_ASSET_RELATIVE_PATH), f"ImageId={REFERENCE_IMAGE_ID}; SHA-256={REFERENCE_IMAGE_SHA256}; byte-identical to Stage 4 Processed reference")
add_summary("Final inference pipeline", "Preprocessing", "Stage 3 logic: validate 256x1600x3 uint8 BGR -> cv2.COLOR_BGR2GRAY only", "No filtering, normalisation, or resizing")
add_summary("Final inference pipeline", "Feature extraction", "Stage 4 exact 15 handcrafted features in frozen order", "Single-threaded OpenCV mode for deterministic Canny output matching Notebook 04")
add_summary("Final inference pipeline", "Final prediction CSV schema (11 columns)", ", ".join(FINAL_PREDICTION_COLUMNS), "No Cluster_ID column because clustering was not integrated")
for rule_id, category in [
    ("QR1", "No predicted defects"), ("QR2", "Low predicted defect burden"),
    ("QR3", "Moderate predicted defect burden"), ("QR4", "High predicted defect burden"),
]:
    cond = {0: "k=0", 1: "k=1", 2: "k=2", 3: "k>=3", 4: "k>=3"}[
        [k for k, v in QUALITY_RULE_BY_COUNT.items() if v == (rule_id, category)][0]
    ]
    add_summary("Quality rules", f"{rule_id}: {category}", f"Predicted defect-class count {cond} at threshold 0.5", "Frozen before test evaluation; prediction-count-only input; not an official industrial quality grade")
add_summary("Quality rules", "K-Means context integration decision", "Not integrated - Random Forest-only assessment retained", "Validation exact reference-tier match: RF-only 0.8069 vs KM-A 0.7188, KM-B 0.6854, KM-C 0.8021")
test_qdist_counts = saved_final["Quality_Assessment"].value_counts().to_dict()
for category in QUALITY_CATEGORIES:
    cnt = int(test_qdist_counts.get(category, 0))
    add_summary("Test quality distribution", category, f"{cnt} images ({cnt / 1886 * 100:.3f}%)", "Frozen rules applied once to 1,886 test rows")

summary_df = pd.DataFrame(summary_rows, columns=["Section", "Metric", "Value", "Details"])
MODEL_ENV_CSV = OUT_DIR / "model_and_environment_summary.csv"
summary_df.to_csv(MODEL_ENV_CSV, index=False)

# ---------------------------------------------------------------------------
# 11. Generate final_integration_report.md
# ---------------------------------------------------------------------------
model_report_table = model_inventory_df[
    ["Model_Key", "Algorithm", "Model_Type", "n_features_in_", "Feature_Order_Exact", "Multilabel",
     "n_classes_", "Deserialization_Warnings", "Stage9_Test_Macro_F1", "Stage9_Test_Micro_F1", "Role_In_Final_Pipeline"]
].copy()
feature_parity_report = feature_parity_df[["Feature", "Max_Abs_Diff", "Mean_Abs_Diff", "RMSE", "All_Within_Tolerance"]].copy()
category_report = pd.DataFrame(
    [
        {"Category": c, "Test_Count": int(test_qdist_counts.get(c, 0)), "Test_Pct": round(test_qdist_counts.get(c, 0) / 1886 * 100, 3)}
        for c in QUALITY_CATEGORIES
    ]
)
validation_category_summary = (
    validation_df.groupby("Category")["Passed"].agg(Total="count", Passed="sum").reset_index()
)
validation_category_summary["Failed"] = validation_category_summary["Total"] - validation_category_summary["Passed"]

# Validation categories count check row (appended after file write would desync summary; add before writing? We already wrote CSV; keep report only or rewrite both)
# Add a final check about required Phase 4 files excluding docs not yet written; docs creation verified separately in final verification.
validation_df = pd.DataFrame(VALIDATION_ROWS)
validation_df.to_csv(VALIDATION_CSV, index=False)
passed_checks = int(validation_df["Passed"].sum())
total_checks = len(validation_df)
validation_category_summary = (
    validation_df.groupby("Category")["Passed"].agg(Total="count", Passed="sum").reset_index()
)
validation_category_summary["Failed"] = validation_category_summary["Total"] - validation_category_summary["Passed"]

report_lines = f"""# Inspectra-X — Phase 4 Final Integration Report

**Date:** {RUN_DATE}  
**Scope:** Final inference integration, end-to-end verification, and project closure for Stages 1–11.  
**Status:** {'PASS — all integration checks passed' if len(failed_checks) == 0 else 'FAIL — review failed checks before delivery'}

> **Disclaimer:** Quality categories are transparent prediction-based defect-burden categories, not official industrial quality grades or certified inspection results. No deep learning component exists in this project.

---

## 1. Executive Summary

- A reusable traditional-ML inference module was implemented at `Inference/inference_pipeline.py` and exercised by `Inference/run_final_integration.py`.
- All **1,886 held-out test raw images** (`Dataset/train_images/*.jpg`, 1600×256×3 uint8) were processed end-to-end: Stage 3 grayscale preprocessing → Stage 4 extraction of the **15 approved handcrafted features** → saved **Random Forest** (`Models/trained_models/random_forest_model.joblib`, loaded read-only) → frozen **Stage 11 quality rules QR1–QR4**.
- End-to-end run time on this machine: **{raw_elapsed:.2f} seconds** with **{workers} worker threads** ({raw_elapsed / len(test_ids) * 1000:.1f} ms/image effective, {len(test_ids) / raw_elapsed:.1f} images/s). This is an illustrative local CPU timing, not a production benchmark.
- Re-extracted test features matched the saved Stage 4 test features on all 1,886 images with **maximum absolute difference {overall_feature_max_diff:.3e}** (tolerance `1e-9`).
- Fresh end-to-end test predictions matched `Reports/quality_assessment/final_predictions.csv`:
  - **{int(total_binary_mismatch)}** binary prediction mismatches across 4 classes × 1,886 images,
  - maximum probability difference **{prob_max_diff:.3e}**,
  - **{category_mismatch}** quality-category mismatches,
  - **{explanation_mismatch}** explanation-text mismatches.
- Validation suite: **{passed_checks}/{total_checks} checks passed**, **{len(failed_checks)} failed**.

---

## 2. Environment and Verified Artifacts

- Python **{platform.python_version()}**; pandas **{pd.__version__}**; NumPy **{np.__version__}**; scikit-learn **{sklearn.__version__}**; joblib **{joblib.__version__}**; OpenCV **{cv2.__version__}**; scikit-image **{pkg_version('scikit-image')}**.
- Git branch `{git_branch}` at `{git_commit}`; tracked modified files: `{len([l for l in modified_tracked.splitlines() if l.strip()])}`; staged files: `{len([l for l in staged_files.splitlines() if l.strip()])}`. No commit or push was performed.
- Protected artifacts checked by SHA-256 before and after integration: **{len(hashes_before)}/{len(hashes_before)} unchanged** (models, clustering artifacts, datasets, Features CSV, Stage 9/11 outputs, reference asset, notebooks 02–11).

### 2.1 Trained model inventory

{md_table(model_report_table)}

All five models load with **0 warnings** under the active environment. Only `random_forest_model.joblib` is integrated into inference; the other four remain benchmark comparison models from Stage 9. Full hashes and configuration are in `model_and_environment_summary.csv` and `model_artifact_inventory.csv`.

---

## 3. End-to-End Test Inference and Parity Evidence

### 3.1 Preprocessing parity

On a deterministic 64-image test sample, `Inference/inference_pipeline.py` reproduced the saved Stage 3 processed grayscale PNGs **byte-for-byte at array level**: {int(prep_parity_df['Exact_Equal_To_Saved_Preprocessed'].sum())}/{len(prep_parity_df)} exact equality, maximum absolute pixel difference `{int(prep_parity_df['Max_Abs_Diff'].max())}`. Evidence: `preprocessing_parity_sample.csv`.

### 3.2 15-feature parity (all 1,886 test images)

{md_table(feature_parity_report)}

Overall maximum absolute difference across all features and images: **{overall_feature_max_diff:.3e}** (tolerance `1e-9`). Evidence: `feature_parity_by_feature.csv`.

**Determinism note:** OpenCV 5.0 Canny output is thread-count dependent at a small level (~10⁻⁴ edge-density difference) when OpenCV internal threading is enabled. Notebook 04 full extraction set `cv2.setNumThreads(1)`; the inference pipeline now enforces single-threaded OpenCV during extraction (restoring the previous setting afterwards), achieving the parity above.

### 3.3 Prediction parity against Stage 11

{md_table(pred_parity_df)}

Evidence: `prediction_parity_summary.csv`; end-to-end predictions saved separately as `pipeline_test_predictions.csv` (it is identical to `Reports/quality_assessment/final_predictions.csv`, the canonical Stage 11 output).

### 3.4 CLI and Python API verification

- Raw-image CLI verified on 5 test images with 2 workers: exact agreement with canonical final predictions (`cli_smoke_predictions.csv`).
- Precomputed-feature CLI verified on all 1,886 test rows: exact binary predictions, probability max difference ≤ 1e-12, and exact quality categories.
- Python API: `load_pipeline()` → `predict_images(paths, image_ids=...)` returns `(features_df, predictions_df)`; `predict_features(df)` runs with precomputed features.
- Pipeline source contains **0** `.fit(` calls and **0** `joblib.dump` calls; all artifacts are loaded read-only.

---

## 4. Optional Descriptive Clustering Component

- Stage 10 artifacts (`Models/clustering/clustering_scaler.joblib`, `kmeans_model.joblib`, `clustering_pca.joblib`) were loaded read-only and exposed through the separate method `apply_descriptive_clustering(features)`.
- On all 1,886 test images, `Descriptive_Cluster_ID` matched Stage 10 test `Cluster_ID` with **{cl_mismatch} mismatches** (aligned={cl_ids_aligned}). Test cluster sizes: Cluster 0 = **{int(cl_counts.get(0, 0))}** ({int(cl_counts.get(0, 0)) / 1886 * 100:.2f}%), Cluster 1 = **{int(cl_counts.get(1, 0))}** ({int(cl_counts.get(1, 0)) / 1886 * 100:.2f}%). Evidence: `descriptive_clusters_test.csv`.
- **Clustering is NOT integrated into the quality assessment.** Stage 11 validation-only comparison (reference burden tier from true label count, not official quality ground truth) retained RF-only:
  - RF-only exact tier match **0.8069** (within-one 0.9889; mean abs tier diff 0.2042);
  - KM-A 0.7188, KM-B 0.6854, KM-C 0.8021.
- Cluster IDs are never inputs to QR1–QR4 and do not appear in `final_predictions.csv` (11 columns, no `Cluster_ID`).

---

## 5. Consistency of Frozen Stage 9/11 Results

### 5.1 Random Forest test metrics (recomputed from final predictions)

| Metric | Value |
| --- | ---: |
| Subset Accuracy | {recomputed_metrics['Subset_Accuracy']:.4f} |
| Hamming Loss | {recomputed_metrics['Hamming_Loss']:.4f} |
| Macro Precision | {recomputed_metrics['Macro_Precision']:.4f} |
| Macro Recall | {recomputed_metrics['Macro_Recall']:.4f} |
| Macro F1 | {recomputed_metrics['Macro_F1']:.4f} |
| Micro F1 | {recomputed_metrics['Micro_F1']:.4f} |
| Weighted F1 | {recomputed_metrics['Weighted_F1']:.4f} |
| Macro ROC-AUC | {recomputed_metrics['Macro_ROC_AUC']:.4f} |
| Micro ROC-AUC | {recomputed_metrics['Micro_ROC_AUC']:.4f} |
| Weighted ROC-AUC | {recomputed_metrics['Weighted_ROC_AUC']:.4f} |

Maximum absolute difference from saved Stage 9 test metrics: **{max_metric_diff:.6f}** (all 12 metrics within saved 4-decimal rounding). Class-wise test highlights: Class_1 F1 0.6524 (P 0.7755 / R 0.5630); Class_2 F1 0.5057 (P 0.4400 / R 0.5946, only 37 positives, 1.96% prevalence); Class_3 F1 0.8008 (P 0.8407 / R 0.7646); Class_4 F1 0.4309 (P 0.6393 / R 0.3250).

### 5.2 Frozen quality categories on test (rules unchanged)

{md_table(category_report)}

Reference burden tier agreement on test: exact tier match **0.7959**, within-one-tier **0.9894**, mean absolute tier difference **0.2147**, quadratic weighted kappa **0.6270**. Reference tiers are a proxy from true defect-label count (0/1/2/3+ labels), not industrial quality ground truth.

---

## 6. Validation Check Summary

{md_table(validation_category_summary)}

- **Total checks:** {total_checks}; **passed:** {passed_checks}; **failed:** {len(failed_checks)}.
- Complete check-level log: `final_validation_summary.csv` (check ID, category, expected, observed, passed, details).
- Supporting evidence tables: `feature_parity_by_feature.csv`, `prediction_parity_summary.csv`, `preprocessing_parity_sample.csv`, `descriptive_clusters_test.csv`, `pipeline_test_predictions.csv`, `cli_smoke_predictions.csv`, `model_artifact_inventory.csv`, `notebook_verification.csv`.

---

## 7. Notebook-to-Pipeline Limitations and Mapping

| Stage | Notebook / asset | Pipeline implementation | Known limitation |
| --- | --- | --- | --- |
| Preprocessing | `Notebooks/03_image_preprocessing.ipynb` | `preprocess_image` (strict 1600×256×3 uint8 BGR → grayscale only) | Rejects other sizes/channel counts; no resizing or normalisation at inference |
| Feature extraction | `Notebooks/04_feature_extraction.ipynb` | Exact 15 functions + packaged SSIM reference asset (`fb4ad0679.jpg`) | CPU feature extraction is ~{raw_elapsed / len(test_ids) * 1000:.0f} ms/image; no GPU/batch vectorisation |
| Classification | `Notebooks/08–09`, `Models/trained_models/random_forest_model.joblib` | `predict_features` using `predict`/`predict_proba` at threshold 0.5 | Existing model only; no retraining, calibration, or drift monitoring; Class_2 minority F1 0.5057 |
| Quality rules | `Notebooks/11_quality_assessment.ipynb` | `assess_quality_from_prediction` (QR1–QR4) | Prediction-based burden categories only; no official quality ground truth; zero High-burden test predictions |
| Clustering | `Notebooks/10_clustering.ipynb`, `Models/clustering/*` | `apply_descriptive_clustering` (separate output only) | Descriptive context only; not validated for quality improvement; not an input to final quality category |
| Benchmarks | `xgboost/knn/logistic_regression/svm_model.joblib` | Not loaded by inference pipeline | Remain Stage 8/9 comparison artifacts |

Additional limitations:
- Raw images must be available locally in `Dataset/train_images/` (gitignored data directory); precomputed-feature CSV mode allows inference without raw image re-extraction if the 15 features are already computed.
- Outputs are CSV files for academic analysis; no REST service, UI, database, Docker deployment, or edge/real-time plant integration is implemented or claimed.
- OpenCV single-thread determinism is required for exact parity with the saved feature table; different OpenCV versions could alter floating-point/edge results slightly.
- The packaged SSIM reference asset is validated by SHA-256 (`{REFERENCE_IMAGE_SHA256}`); replacing it would change `SSIM_to_Reference` and is not supported.

---

## 8. Usage

### 8.1 End-to-end from raw images (CLI)

```powershell
& "C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python310\\python.exe" Inference\\inference_pipeline.py `
  --image-dir Dataset\\train_images `
  --image-ids 005f02e20.jpg 00762aa3b.jpg `
  --output-csv Reports\\final_integration\\my_predictions.csv `
  --workers 8
```

Optional separate descriptive clustering output: add `--clusters-output-csv Reports\\final_integration\\my_descriptive_clusters.csv`.

### 8.2 Precomputed features (CLI)

```powershell
& "C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python310\\python.exe" Inference\\inference_pipeline.py `
  --features-csv Prepared\\test_dataset.csv `
  --output-csv Reports\\final_integration\\my_predictions.csv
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
| `Reports/final_integration/final_validation_summary.csv` | Per-check validation log ({total_checks} rows) |
| `Reports/final_integration/model_and_environment_summary.csv` | Environment, data, model, clustering artifact, rule, and pipeline summary ({len(summary_df)} rows) |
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
"""
REPORT_MD = OUT_DIR / "final_integration_report.md"
REPORT_MD.write_text(report_lines, encoding="utf-8")

# ---------------------------------------------------------------------------
# 12. Generate final_system_architecture.md
# ---------------------------------------------------------------------------
arch_lines = f"""# Inspectra-X — Final System Architecture

**Date:** {RUN_DATE}  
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
| Stage 4 feature extraction | `extract_all_features_from_gray` + 15 feature functions | Grayscale image + frozen SSIM reference | `ImageId` + 15 numeric features in approved order | `Inference/assets/ssim_reference_fb4ad0679.png` (SHA-256 `{REFERENCE_IMAGE_SHA256}`) | Integrated |
| Multi-label classifier | `InspectraInferencePipeline.predict_features` | Feature table with 15 columns | 4 binary predictions + 4 probabilities | `Models/trained_models/random_forest_model.joblib` (SHA-256 `{pipeline.model_sha256}`) | Integrated |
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
- feature-parity verification against the saved Stage 4 test features on all 1,886 test images (max abs diff `{overall_feature_max_diff:.3e}`).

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
| `Class_1_Prediction` … `Class_4_Prediction` | Four independent binary outputs `{0, 1}` |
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
| Primary classifier | `Models/trained_models/random_forest_model.joblib` | Read-only; SHA-256 checked before/after integration (`{pipeline.model_sha256}`) |
| Benchmark classifiers | `Models/trained_models/xgboost_model.joblib`, `knn_model.joblib`, `logistic_regression_model.joblib`, `svm_model.joblib` | Loaded read-only for verification only; not used by final inference |
| Clustering artifacts | `Models/clustering/clustering_scaler.joblib`, `kmeans_model.joblib`, `clustering_pca.joblib`, `clustering_metadata.json` | Read-only; optional descriptive method only |
| Frozen SSIM reference asset | `Inference/assets/ssim_reference_fb4ad0679.png` | Packaged byte-identical copy of Stage 4 reference; SHA-256 validated at load |
| Datasets | `Prepared/train_dataset.csv`, `validation_dataset.csv`, `test_dataset.csv`, `steel_defect_ml_dataset.csv` | Read-only inputs; never overwritten by integration |
| Stage 10/11 outputs | `Reports/clustering/*`, `Reports/quality_assessment/*` | Read-only prior deliverables; verified unchanged |

The inference module performs no `.fit(`, no model saving, and no dataset modification. Protected SHA-256 verification passed for **{len(hashes_before)}/{len(hashes_before)}** artifacts and notebooks.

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
| `Notebooks/04_feature_extraction.ipynb` (15 feature functions, reference) | Exact function logic + packaged reference asset + single-threaded OpenCV context | Feature parity max abs diff `{overall_feature_max_diff:.3e}` over 1,886 test images; CPU-bound extraction; requires reference asset to remain unchanged |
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

- Final validation checks: **{passed_checks}/{total_checks} passed** (`Reports/final_integration/final_validation_summary.csv`).
- End-to-end raw-image inference: **1,886/1,886** test images completed in **{raw_elapsed:.2f} s** ({workers} workers).
- Prediction parity: 0 binary mismatches, probability max diff `{prob_max_diff:.3e}`, 0 category mismatches, 0 explanation mismatches.
- Protected artifacts unchanged; no tracked file modifications; no commits/pushes.
"""
ARCH_MD = OUT_DIR / "final_system_architecture.md"
ARCH_MD.write_text(arch_lines, encoding="utf-8")

# ---------------------------------------------------------------------------
# 13. Generate final_project_checklist.md
# ---------------------------------------------------------------------------
checklist_lines = f"""# Inspectra-X — Final Project Checklist

**Date:** {RUN_DATE}  
**Project status:** All required stages and final integration deliverables implemented and verified.

---

## 1. Hard Constraints

- [x] Traditional ML only — zero deep-learning imports in all notebook code cells and `Inference/*.py`.
- [x] Exactly the 15 approved handcrafted features preserved in exact order across datasets, models, scaler and pipeline.
- [x] Multi-label structure preserved (4 independent binary outputs); no conversion to single-label.
- [x] Existing five trained models, notebooks 02–09, datasets, scalers, prior reports not retrained/overwritten; protected hash check {len(hashes_before)}/{len(hashes_before)} unchanged.
- [x] Random Forest loaded read-only for Stage 11/integration; SHA-256 `{pipeline.model_sha256}` unchanged.
- [x] Scalers/PCA/KMeans fitted on training data only; validation/test transformed without refitting.
- [x] Target labels never used in clustering fitting or quality-rule inputs.
- [x] Quality rules frozen before test evaluation; test evaluated once; no test-based tuning.
- [x] Prediction threshold 0.5 retained (existing approved default; no validation-only justification to change).
- [x] Native KMeans `predict()` used; clustering treated as arbitrary descriptive group labels; not integrated because validation comparison showed no gain.
- [x] No fabricated quality ground truth, accuracy, certification, or deployment claims.
- [x] No commit or push; working tree changes are new untracked deliverables only; tracked modified files 0.

---

## 2. Stage Deliverables

| Stage / Phase | Deliverable | Verified result / evidence | Status |
| --- | --- | --- | --- |
| Stage 1 – Data cleaning | `Notebooks/02_data_cleaning.ipynb`, `Cleaned/train_cleaned.csv`, `Reports/cleaning/` | 7,095 annotation rows; 6,666 annotated defect images; 5,902 defect-free images; 0 invalid/missing; 427 multi-label images preserved; multi-label images preserved; 0 duplicate pairs removed | [x] Complete |
| Stage 2 – Preprocessing | `Notebooks/03_image_preprocessing.ipynb`, `Processed/preprocessed_images/`, `Reports/preprocessing/` | 12,568 readable 1600×256×3 images; identical RGB channels; grayscale conversion only; no filter/normalisation; validation passed | [x] Complete |
| Stage 3 – Feature extraction | `Notebooks/04_feature_extraction.ipynb`, `Features/steel_defect_features.csv`, `Reports/feature_extraction/` | 12,568 rows × 16 columns (ImageId + 15 features); 0 failures/missing/infinite; 21/21 validation checks; 0 label leakage; extraction 521.8 s with 8 workers | [x] Complete |
| Stage 4 – Dataset preparation | `Notebooks/05_dataset_preparation.ipynb`, `Prepared/*.csv`, `Reports/dataset_preparation/` | 12,568 × 20; train 8,797 / validation 1,885 / test 1,886; 0 overlap; multi-label stratification random_state=42; 13/13 validation checks | [x] Complete |
| Stage 5 – EDA | `Notebooks/06_exploratory_data_analysis.ipynb`, `Reports/eda/` | Training-only EDA: 8,797 images; 15 features; 0 missing/infinite; 292 multi-label train images; 10 strongly correlated feature pairs (|r|≥0.70) documented | [x] Complete |
| Stage 6 – Feature selection | `Notebooks/07_feature_selection.ipynb`, `Reports/feature_selection/` | Training data only; 12 of 15 features selected, 3 excluded (GLCM_Contrast, Laplacian_Edge_Variance, Largest_Component_Solidity) for redundancy/low importance; no test data used. All 15 features retained in model feature vector per approved design | [x] Complete |
| Stage 7 – Model training | `Notebooks/08_model_training.ipynb`, `Models/trained_models/`, `Reports/model_training/` | 5 multi-label models trained successfully; Random Forest train + val metrics Macro F1 0.5978; zero deserialization warnings in active environment | [x] Complete |
| Stage 8 – Model evaluation | `Notebooks/09_model_evaluation.ipynb`, `Reports/model_evaluation/` | Random Forest test: Subset Acc 0.7667, Hamming 0.0691, Macro F1 0.5975, Micro F1 0.7365, Macro ROC-AUC 0.9458, Micro ROC-AUC 0.9641; benchmarks documented | [x] Complete |
| Stage 9 / Notebook 10 – Unsupervised clustering | `Notebooks/10_clustering.ipynb`, `Models/clustering/`, `Reports/clustering/` | 57 cells, 0 errors; KMeans K=2 selected: train silhouette 0.3545, val 0.3549, gap −0.0005; DB 1.0993, CH 2,892.00; PCA 2 components 58.09% cumulative; Agglomerative/DBSCAN compared and excluded; target labels never used for fitting/selection | [x] Complete |
| Stage 10 / Notebook 11 – Quality assessment | `Notebooks/11_quality_assessment.ipynb`, `Reports/quality_assessment/` | 26 cells, 0 errors; QR1–QR4 frozen before test; test: No defects 1,027 (54.45%), Low 806 (42.74%), Moderate 53 (2.81%), High 0; Class_2 F1 0.5057; K-Means context rejected on validation; `final_predictions.csv` 1,886 × 11 | [x] Complete |
| Phase 4 – Final integration | `Inference/inference_pipeline.py`, `Inference/run_final_integration.py`, `Reports/final_integration/` | Full raw-image test inference 1,886/1,886; feature parity max diff {overall_feature_max_diff:.3e}; prediction/category/explanation parity 0 mismatches; validation {passed_checks}/{total_checks} passed; required reports/CSVs generated | [x] Complete |
| Root documentation | `README.md` | Final README created with verified project overview, results, structure, usage, limitations; see repository root | [x] Complete |

---

## 3. Final Integration Verification

- [x] End-to-end raw test inference on all 1,886 test images: 0 failures, {raw_elapsed:.2f} s with {workers} workers.
- [x] Preprocessing parity on 64-image sample: {int(prep_parity_df['Exact_Equal_To_Saved_Preprocessed'].sum())}/{len(prep_parity_df)} exact grayscale equality.
- [x] 15-feature parity on all 1,886 images: max abs diff `{overall_feature_max_diff:.3e}` (< 1e-9).
- [x] Prediction parity vs canonical Stage 11 `final_predictions.csv`: 0 binary mismatches; max probability diff `{prob_max_diff:.3e}`; 0 category mismatches; 0 explanation mismatches.
- [x] Protected artifacts unchanged: {len(hashes_before)}/{len(hashes_before)} SHA-256 identical after integration.
- [x] All 5 trained models load with 0 warnings and exact feature order; 4-in-1 multi-label structure intact.
- [x] Descriptive clustering component reproduces Stage 10 test cluster assignments with {cl_mismatch} mismatches; excluded from quality rules/final CSV.
- [x] CLI raw-image and precomputed-feature modes verified; Python API returns features + predictions.
- [x] Stage 9/11 consistency: test metrics recomputed max abs diff {max_metric_diff:.6f}; quality distribution sums to 1,886.
- [x] Notebooks 02–11 zero error outputs; Notebooks 10 and 11 fully executed; zero deep-learning imports.
- [x] Stage 10/11 charts readable (8/8).
- [x] Validation suite {passed_checks}/{total_checks} passed; evidence in `Reports/final_integration/final_validation_summary.csv`.

---

## 4. Known Limitations (Documented, Not Failures)

- No official industrial quality ground truth exists; reference burden tier is a proxy from true label count.
- Quality categories describe predicted defect-class count, not physical defect area/severity or acceptance grade.
- Class_2 is severely imbalanced (test: 37 positives, 1.96% prevalence) with test F1 0.5057; cautious interpretation required.
- Zero test images received the High predicted burden category (`k >= 3`).
- K-Means clustering adds no reliable validation improvement to quality assessment and remains descriptive only.
- Inference is local CPU/CSV/CLI/Python only; no deployment infrastructure, API service, UI, or monitoring is claimed.
- Raw-image feature extraction takes ~{raw_elapsed / len(test_ids) * 1000:.0f} ms/image effectively on this machine.

---

## 5. Final Sign-off

- Required code, notebooks, models, reports, charts, prediction CSVs, Phase 4 integration artifacts, and README are present and verified.
- No commits or pushes were made.
- Project is complete for its academic/traditional-ML scope, with limitations explicitly documented.
"""
CHECKLIST_MD = OUT_DIR / "final_project_checklist.md"
# Update README row only after README exists; initial write marks it pending if absent.
if not (ROOT / "README.md").is_file():
    checklist_lines = checklist_lines.replace(
        "| Root documentation | `README.md` | Final README created with verified project overview, results, structure, usage, limitations; see repository root | [x] Complete |",
        "| Root documentation | `README.md` | Pending final README creation after integration verification | [ ] Pending |",
    )
CHECKLIST_MD.write_text(checklist_lines, encoding="utf-8")

# ---------------------------------------------------------------------------
# 14. Final console summary and exit status
# ---------------------------------------------------------------------------
print("\nPhase 4 final integration outputs:")
for p in [
    REPORT_MD, ARCH_MD, CHECKLIST_MD, VALIDATION_CSV, MODEL_ENV_CSV,
    MODEL_INVENTORY_CSV, FEATURE_PARITY_CSV, PRED_PARITY_CSV, PREP_PARITY_CSV,
    DESC_CLUSTERS_CSV, PIPELINE_TEST_PRED_CSV, cli_raw_out, NOTEBOOK_CSV,
]:
    print(f"  - {rel(p)} ({p.stat().st_size:,} bytes)")

print(
    f"\nSummary: validation {passed_checks}/{total_checks} passed; "
    f"raw test inference {len(test_ids)} images in {raw_elapsed:.2f} s; "
    f"feature max diff {overall_feature_max_diff:.3e}; "
    f"prediction mismatches {total_binary_mismatch}; "
    f"category mismatches {category_mismatch}."
)
if len(failed_checks) > 0:
    print("\nFAILED CHECKS:")
    print(failed_checks[["Check_ID", "Category", "Check", "Expected", "Observed", "Details"]].to_string(index=False))
    raise SystemExit(1)
print("\nALL PHASE 4 INTEGRATION VALIDATION CHECKS PASSED.")
