"""Inspectra-X final inference pipeline (traditional ML only).

This module is the reusable Phase 4 integration layer. It chains:
    raw 1600x256 steel-surface image
      -> Stage 3 preprocessing (BGR -> grayscale only; no filtering/normalisation)
      -> Stage 4 extraction of the 15 approved handcrafted features
      -> saved Random Forest multi-label classifier (threshold 0.5, no retraining)
      -> frozen Stage 11 prediction-based quality burden rules (QR1-QR4)

A separate descriptive clustering method is provided for Stage 10 artifacts
(StandardScaler fitted on training data + KMeans K=2 + PCA projection). It is
kept strictly outside the quality assessment: Stage 11 found no validation
improvement from cluster context, so cluster IDs are NOT part of the final
quality predictions.

All models/artifacts are loaded read-only. No deep learning library is used.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import convex_hull_image, skeletonize

# ---------------------------------------------------------------------------
# Approved constants (must stay in this exact order everywhere)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: List[str] = [
    "GLCM_Contrast",
    "GLCM_Correlation",
    "GLCM_Energy",
    "LBP_Histogram_Entropy",
    "Gabor_Response_Energy",
    "Canny_Edge_Density",
    "Sobel_Edge_Magnitude_Mean",
    "Laplacian_Edge_Variance",
    "Connected_Component_Count",
    "Largest_Component_Solidity",
    "Defect_Aspect_Ratio",
    "Skeleton_Branching_Complexity",
    "Image_Entropy",
    "SSIM_to_Reference",
    "Fourier_Peak_Frequency",
]

TARGET_COLUMNS: List[str] = ["Class_1", "Class_2", "Class_3", "Class_4"]
ID_COLUMN = "ImageId"
PREDICTION_THRESHOLD = 0.5

QUALITY_CATEGORIES: List[str] = [
    "No predicted defects",
    "Low predicted defect burden",
    "Moderate predicted defect burden",
    "High predicted defect burden",
]

QUALITY_RULE_BY_COUNT: Dict[int, Tuple[str, str]] = {
    0: ("QR1", "No predicted defects"),
    1: ("QR2", "Low predicted defect burden"),
    2: ("QR3", "Moderate predicted defect burden"),
    3: ("QR4", "High predicted defect burden"),
    4: ("QR4", "High predicted defect burden"),
}

FINAL_PREDICTION_COLUMNS: List[str] = (
    ["ImageId"]
    + [f"{c}_Prediction" for c in TARGET_COLUMNS]
    + [f"{c}_Probability" for c in TARGET_COLUMNS]
    + ["Quality_Assessment", "Assessment_Explanation"]
)

# ---------------------------------------------------------------------------
# Stage 3 preprocessing constants and function (exact notebook 03 logic)
# ---------------------------------------------------------------------------
EXPECTED_HEIGHT = 256
EXPECTED_WIDTH = 1600
EXPECTED_CHANNELS = 3
EXPECTED_DTYPE = np.uint8


def preprocess_image(bgr_img: np.ndarray) -> np.ndarray:
    """Stage 3 validated preprocessing: BGR -> grayscale only.

    Input must be a uint8 BGR array shaped (256, 1600, 3). Dimensions and dtype
    are preserved; no filtering, resizing or intensity normalisation is applied.
    """
    if bgr_img is None:
        raise ValueError("Input image is None / unreadable")
    if bgr_img.dtype != EXPECTED_DTYPE:
        raise ValueError(f"Unexpected dtype: {bgr_img.dtype}")
    if bgr_img.ndim != 3 or bgr_img.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH, EXPECTED_CHANNELS):
        raise ValueError(f"Unexpected shape: {bgr_img.shape}")
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    if gray.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH) or gray.dtype != EXPECTED_DTYPE:
        raise ValueError(f"Unexpected grayscale output: shape={gray.shape}, dtype={gray.dtype}")
    return gray


# ---------------------------------------------------------------------------
# Stage 4 feature-extraction constants and functions (exact notebook 04 logic)
# ---------------------------------------------------------------------------
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
GLCM_LEVELS = 32

LBP_POINTS = 8
LBP_RADIUS = 1.0
LBP_METHOD = "uniform"
LBP_BINS = LBP_POINTS + 2

GABOR_KSIZE = (11, 11)
GABOR_SIGMA = 2.0
GABOR_LAMBDA = 5.0
GABOR_GAMMA = 0.5
GABOR_THETAS = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)

SOBEL_KSIZE = 3
LAPLACIAN_KSIZE = 3
CANNY_HIGH_PERCENTILE = 95.0
CANNY_LOW_RATIO = 0.5

SEG_BG_SIGMA = 15.0
SEG_RESIDUAL_SIGMA = 2.0
SEG_LOW_PERCENTILE = 95.0
SEG_HIGH_PERCENTILE = 99.0
SEG_MIN_AREA = 100
PAD_INTENSITY_THRESHOLD = 5
PAD_MIN_AREA = 500
PAD_DILATE_KSIZE = 21

SSIM_SIGMA = 1.5
SSIM_DATA_RANGE = 255.0
SSIM_C1 = (0.01 * SSIM_DATA_RANGE) ** 2
SSIM_C2 = (0.03 * SSIM_DATA_RANGE) ** 2

REFERENCE_IMAGE_ID = "fb4ad0679.jpg"
REFERENCE_ASSET_RELATIVE_PATH = Path("Inference") / "assets" / "ssim_reference_fb4ad0679.png"
REFERENCE_IMAGE_SHA256 = "c535a74747387af8cd2cbf25e35d4873d525e6bf5627ea4708e2bc93b8ae01be"


def validate_gray_image(gray: np.ndarray) -> Tuple[bool, str]:
    """Validate a preprocessed grayscale image; return (ok, message)."""
    if gray is None:
        return False, "Image is None / unreadable"
    if not isinstance(gray, np.ndarray):
        return False, f"Expected numpy.ndarray, got {type(gray).__name__}"
    if gray.dtype != np.uint8:
        return False, f"Expected dtype uint8, got {gray.dtype}"
    if gray.ndim != 2:
        return False, f"Expected single-channel 2D array, got shape {gray.shape}"
    if gray.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH):
        return False, f"Expected shape {(EXPECTED_HEIGHT, EXPECTED_WIDTH)}, got {gray.shape}"
    return True, ""


def glcm_features(gray: np.ndarray) -> Tuple[Dict[str, float], Dict[str, bool]]:
    """GLCM contrast, correlation and energy averaged over distances/angles."""
    q = (gray >> 3).astype(np.uint8)
    P = graycomatrix(
        q,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    contrast = float(np.mean(graycoprops(P, "contrast")))
    energy = float(np.mean(graycoprops(P, "energy")))
    flags: Dict[str, bool] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = np.asarray(graycoprops(P, "correlation"), dtype=np.float64)
    finite_corr = corr[np.isfinite(corr)]
    if finite_corr.size > 0:
        correlation = float(np.mean(finite_corr))
    else:
        correlation = 1.0 if np.unique(q).size <= 1 else 0.0
        flags["glcm_correlation_fallback"] = True
    return {
        "GLCM_Contrast": contrast,
        "GLCM_Correlation": correlation,
        "GLCM_Energy": energy,
    }, flags


def lbp_histogram_entropy(gray: np.ndarray) -> float:
    """Shannon entropy (base 2) of the uniform LBP histogram (P=8, R=1)."""
    lbp = local_binary_pattern(gray, P=LBP_POINTS, R=LBP_RADIUS, method=LBP_METHOD)
    codes = np.rint(lbp).astype(np.uint8)
    counts = np.bincount(codes.ravel(), minlength=LBP_BINS).astype(np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def gabor_response_energy(gray: np.ndarray) -> float:
    """Mean quadrature Gabor response energy averaged over four orientations."""
    g = gray.astype(np.float32)
    total_energy = 0.0
    for theta in GABOR_THETAS:
        kernel_real = cv2.getGaborKernel(
            GABOR_KSIZE, GABOR_SIGMA, theta, GABOR_LAMBDA, GABOR_GAMMA, 0.0, ktype=cv2.CV_32F
        )
        kernel_imag = cv2.getGaborKernel(
            GABOR_KSIZE, GABOR_SIGMA, theta, GABOR_LAMBDA, GABOR_GAMMA, np.pi / 2.0, ktype=cv2.CV_32F
        )
        kernel_real -= kernel_real.mean()
        kernel_imag -= kernel_imag.mean()
        resp_real = cv2.filter2D(g, cv2.CV_32F, kernel_real, borderType=cv2.BORDER_REFLECT)
        resp_imag = cv2.filter2D(g, cv2.CV_32F, kernel_imag, borderType=cv2.BORDER_REFLECT)
        total_energy += float(np.mean(resp_real * resp_real + resp_imag * resp_imag))
    return float(total_energy / len(GABOR_THETAS))


def sobel_gradient_maps(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 3x3 Sobel gx, gy and gradient magnitude (float32)."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=SOBEL_KSIZE, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=SOBEL_KSIZE, borderType=cv2.BORDER_REFLECT)
    magnitude = np.sqrt(gx * gx + gy * gy)
    return gx, gy, magnitude


def canny_edge_map(gray: np.ndarray, magnitude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool]:
    """Adaptive Canny edge map using percentile-based hysteresis thresholds."""
    if magnitude is None:
        _, _, magnitude = sobel_gradient_maps(gray)
    max_mag = float(magnitude.max())
    if max_mag <= 0.0:
        return np.zeros_like(gray, dtype=np.uint8), True
    high_threshold = float(np.percentile(magnitude, CANNY_HIGH_PERCENTILE))
    if high_threshold <= 0.0:
        return np.zeros_like(gray, dtype=np.uint8), True
    low_threshold = CANNY_LOW_RATIO * high_threshold
    edges = cv2.Canny(gray, low_threshold, high_threshold, apertureSize=3, L2gradient=True)
    return edges, False


def edge_features(gray: np.ndarray) -> Tuple[Dict[str, float], Dict[str, bool]]:
    """Canny edge density, mean Sobel magnitude and Laplacian variance."""
    _, _, magnitude = sobel_gradient_maps(gray)
    edges, canny_flat = canny_edge_map(gray, magnitude)
    canny_density = float((edges > 0).mean())
    sobel_mean = float(magnitude.mean())
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F, ksize=LAPLACIAN_KSIZE).var())
    flags: Dict[str, bool] = {}
    if canny_flat:
        flags["canny_flat"] = True
    return {
        "Canny_Edge_Density": canny_density,
        "Sobel_Edge_Magnitude_Mean": sobel_mean,
        "Laplacian_Edge_Variance": laplacian_variance,
    }, flags


def padding_exclusion_mask(gray: np.ndarray) -> np.ndarray:
    """Exclude near-black border-connected padding regions (and a safety margin)."""
    low = (gray <= PAD_INTENSITY_THRESHOLD).astype(np.uint8)
    exclusion = np.zeros_like(low)
    if not low.any():
        return exclusion.astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=8)
    h, w = gray.shape
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        touches_border = (x == 0 or y == 0 or x + ww == w or y + hh == h)
        if area >= PAD_MIN_AREA and touches_border:
            exclusion[labels == i] = 1
    if exclusion.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (PAD_DILATE_KSIZE, PAD_DILATE_KSIZE))
        exclusion = cv2.dilate(exclusion, kernel)
    return exclusion.astype(bool)


def segment_candidate_defects(
    gray: np.ndarray,
    low_percentile: float = SEG_LOW_PERCENTILE,
    high_percentile: float = SEG_HIGH_PERCENTILE,
    min_area: int = SEG_MIN_AREA,
) -> dict:
    """Segment candidate defect regions from an image only (no annotation masks)."""
    seg = {
        "mask": np.zeros_like(gray, dtype=np.uint8),
        "largest_mask": np.zeros_like(gray, dtype=np.uint8),
        "component_count": 0,
        "largest_area": 0,
        "low_threshold": None,
        "high_threshold": None,
        "excluded_fraction": 0.0,
        "flags": {},
    }
    g = gray.astype(np.float32)
    background = cv2.GaussianBlur(g, (0, 0), sigmaX=SEG_BG_SIGMA, borderType=cv2.BORDER_REFLECT)
    residual = np.abs(g - background)
    residual_s = cv2.GaussianBlur(residual, (0, 0), sigmaX=SEG_RESIDUAL_SIGMA, borderType=cv2.BORDER_REFLECT)

    exclusion = padding_exclusion_mask(gray)
    seg["excluded_fraction"] = float(exclusion.mean())
    valid = ~exclusion
    vals = residual_s[valid]
    if vals.size == 0 or float(vals.max()) <= 0.0:
        seg["flags"]["no_candidate_component"] = True
        return seg

    low = float(np.percentile(vals, low_percentile))
    high = float(np.percentile(vals, high_percentile))
    seg["low_threshold"] = low
    seg["high_threshold"] = high
    if high <= low:
        seg["flags"]["no_candidate_component"] = True
        return seg

    mask = apply_hysteresis_threshold(residual_s, low, high) & valid
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not keep:
        seg["flags"]["no_candidate_component"] = True
        return seg

    largest_label = max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    seg["mask"] = np.isin(labels, keep).astype(np.uint8)
    seg["largest_mask"] = (labels == largest_label).astype(np.uint8)
    seg["component_count"] = int(len(keep))
    seg["largest_area"] = int(stats[largest_label, cv2.CC_STAT_AREA])
    return seg


def morphological_features(gray: np.ndarray) -> Tuple[Dict[str, float], Dict[str, bool], dict]:
    """Four morphological features from the largest candidate defect component."""
    flags: Dict[str, bool] = {}
    seg = segment_candidate_defects(gray)
    flags.update(seg["flags"])
    if seg["component_count"] == 0:
        flags["no_candidate_component"] = True
        return {
            "Connected_Component_Count": 0,
            "Largest_Component_Solidity": 0.0,
            "Defect_Aspect_Ratio": 0.0,
            "Skeleton_Branching_Complexity": 0.0,
        }, flags, seg

    largest = seg["largest_mask"]
    area = float(largest.sum())
    ys, xs = np.where(largest > 0)
    bbox_h = float(ys.max() - ys.min() + 1)
    bbox_w = float(xs.max() - xs.min() + 1)
    aspect_ratio = max(bbox_w, bbox_h) / max(1.0, min(bbox_w, bbox_h))

    # Convex hull computed in pixel units on the bounding-box crop so solidity
    # is always in [0, 1] (pixel area / convex-hull pixel area).
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    try:
        hull_mask = convex_hull_image(largest[y0:y1, x0:x1].astype(bool))
        hull_area = float(hull_mask.sum())
        solidity = float(min(1.0, area / hull_area)) if hull_area > 0.0 else 0.0
        if hull_area <= 0.0:
            flags["solidity_fallback"] = True
    except Exception:
        solidity = 0.0
        flags["solidity_fallback"] = True

    skeleton = skeletonize(largest.astype(bool))
    skeleton_length = int(skeleton.sum())
    if skeleton_length > 0:
        neighbor_count = cv2.filter2D(
            skeleton.astype(np.uint8), cv2.CV_16S, np.ones((3, 3), np.uint8)
        ) - skeleton.astype(np.int16)
        branch_points = int((skeleton & (neighbor_count >= 3)).sum())
        branching = float(branch_points / skeleton_length)
    else:
        branching = 0.0
        flags["skeleton_fallback"] = True

    return {
        "Connected_Component_Count": int(seg["component_count"]),
        "Largest_Component_Solidity": float(solidity),
        "Defect_Aspect_Ratio": float(aspect_ratio),
        "Skeleton_Branching_Complexity": branching,
    }, flags, seg


def image_entropy(gray: np.ndarray) -> float:
    """Shannon entropy (base 2) of the 256-bin grayscale histogram."""
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = counts / counts.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def ssim_opencv(
    a: np.ndarray,
    b: np.ndarray,
    sigma: float = SSIM_SIGMA,
    data_range: float = SSIM_DATA_RANGE,
) -> float:
    """Gaussian-window SSIM between two 2D grayscale images (float32)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mu_a = cv2.GaussianBlur(a, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)
    mu_b = cv2.GaussianBlur(b, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    var_a = cv2.GaussianBlur(a * a, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT) - mu_a2
    var_b = cv2.GaussianBlur(b * b, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT) - mu_b2
    cov_ab = cv2.GaussianBlur(a * b, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT) - mu_ab
    numerator = (2.0 * mu_ab + SSIM_C1) * (2.0 * cov_ab + SSIM_C2)
    denominator = (mu_a2 + mu_b2 + SSIM_C1) * (var_a + var_b + SSIM_C2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def ssim_to_reference(gray: np.ndarray, reference_gray: np.ndarray) -> float:
    """SSIM of an image against the fixed validated reference image."""
    if reference_gray is None or reference_gray.shape != gray.shape:
        raise ValueError("Reference image shape does not match input image shape.")
    return ssim_opencv(gray, reference_gray)


def fourier_peak_frequency(gray: np.ndarray) -> Tuple[float, Dict[str, bool]]:
    """Radial spatial frequency (cycles/pixel) of the strongest non-DC FFT peak."""
    h, w = gray.shape
    g = gray.astype(np.float32)
    g = g - g.mean()
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(g * window))
    magnitude = np.abs(spectrum)
    cy, cx = h // 2, w // 2
    magnitude[cy, cx] = 0.0
    if float(magnitude.max()) <= 0.0:
        return 0.0, {"fft_flat": True}
    peak_row, peak_col = np.unravel_index(np.argmax(magnitude), magnitude.shape)
    fy = (peak_row - cy) / float(h)
    fx = (peak_col - cx) / float(w)
    return float(np.hypot(fx, fy)), {}


def statistical_spectral_features(
    gray: np.ndarray, reference_gray: np.ndarray
) -> Tuple[Dict[str, float], Dict[str, bool]]:
    """Image entropy, SSIM to reference and Fourier peak frequency."""
    flags: Dict[str, bool] = {}
    freq, fft_flags = fourier_peak_frequency(gray)
    flags.update(fft_flags)
    return {
        "Image_Entropy": image_entropy(gray),
        "SSIM_to_Reference": ssim_to_reference(gray, reference_gray),
        "Fourier_Peak_Frequency": freq,
    }, flags


def extract_all_features_from_gray(
    gray: np.ndarray,
    reference_gray: np.ndarray,
    image_id: Optional[str] = None,
) -> Tuple[Dict[str, object], Dict[str, bool]]:
    """Compute all 15 approved features from one preprocessed grayscale image.

    Returns (row, flags) where row starts with ImageId (when provided) followed
    by the 15 features in the exact approved order.
    """
    ok, message = validate_gray_image(gray)
    if not ok:
        raise ValueError(f"{image_id or '<array>'}: {message}")

    flags: Dict[str, bool] = {}
    glcm_feats, glcm_flags = glcm_features(gray)
    flags.update(glcm_flags)

    texture_feats = {
        **glcm_feats,
        "LBP_Histogram_Entropy": lbp_histogram_entropy(gray),
        "Gabor_Response_Energy": gabor_response_energy(gray),
    }

    edge_feats, edge_flags = edge_features(gray)
    flags.update(edge_flags)

    morph_feats, morph_flags, _ = morphological_features(gray)
    flags.update(morph_flags)

    stat_feats, stat_flags = statistical_spectral_features(gray, reference_gray)
    flags.update(stat_flags)

    all_feats = {**texture_feats, **edge_feats, **morph_feats, **stat_feats}
    ordered_feats = {name: all_feats[name] for name in FEATURE_COLUMNS}
    if list(ordered_feats.keys()) != FEATURE_COLUMNS:
        raise RuntimeError("Feature ordering mismatch")

    row: Dict[str, object] = {}
    if image_id is not None:
        row[ID_COLUMN] = image_id
    row.update(ordered_feats)
    return row, flags


@contextmanager
def _single_threaded_opencv() -> Iterator[None]:
    """Force OpenCV single-threaded mode for deterministic Canny output.

    Notebook 04 full extraction used cv2.setNumThreads(1). OpenCV 5.0 Canny
    output varies slightly with internal thread count, so the pipeline uses
    the same single-threaded setting while extracting features.
    """
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


def _extract_features_from_preprocessed_path_impl(
    image_path: Path, reference_gray: np.ndarray
) -> Tuple[Dict[str, object], Dict[str, bool]]:
    gray = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    image_id = image_path.stem + ".jpg" if image_path.suffix.lower() == ".png" else image_path.name
    return extract_all_features_from_gray(gray, reference_gray, image_id=image_id)


def extract_features_from_preprocessed_path(
    image_path: Union[str, Path], reference_gray: np.ndarray
) -> Tuple[Dict[str, object], Dict[str, bool]]:
    """Extract the 15 features from a saved preprocessed grayscale PNG."""
    with _single_threaded_opencv():
        return _extract_features_from_preprocessed_path_impl(Path(image_path), reference_gray)


def _extract_features_from_raw_image_impl(
    image_path: Path, reference_gray: np.ndarray
) -> Tuple[Dict[str, object], Dict[str, bool]]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Unreadable image: {image_path}")
    gray = preprocess_image(bgr)
    return extract_all_features_from_gray(gray, reference_gray, image_id=image_path.name)


def extract_features_from_raw_image(
    image_path: Union[str, Path], reference_gray: np.ndarray
) -> Tuple[Dict[str, object], Dict[str, bool]]:
    """End-to-end single image path: raw JPG -> Stage 3 preprocessing -> 15 features."""
    with _single_threaded_opencv():
        return _extract_features_from_raw_image_impl(Path(image_path), reference_gray)


# ---------------------------------------------------------------------------
# Stage 11 frozen quality assessment rule
# ---------------------------------------------------------------------------
def assess_quality_from_prediction(pred_row: np.ndarray, prob_row: np.ndarray) -> Tuple[str, str, str]:
    """Apply frozen QR1-QR4 using only the four binary predictions.

    Returns (rule_id, quality_category, explanation). Probabilities are included
    only in the human-readable explanation, never in the rule decision.
    """
    pred_row = np.asarray(pred_row, dtype=int)
    prob_row = np.asarray(prob_row, dtype=float)
    count = int(pred_row.sum())
    rule_id, category = QUALITY_RULE_BY_COUNT[count]
    pos_idx = np.where(pred_row == 1)[0]
    if len(pos_idx) == 0:
        detail = f"no defect class predicted (max probability {float(prob_row.max()):.3f})"
    else:
        detail = ", ".join(
            f"{TARGET_COLUMNS[j]} (p={float(prob_row[j]):.3f})" for j in pos_idx
        )
    explanation = (
        f"{rule_id}: {count}/4 predicted defect classes -> {category}. "
        f"Predicted positives: {detail}. "
        f"Frozen Random-Forest prediction-based burden rule (threshold 0.50); "
        f"not an official quality grade."
    )
    return rule_id, category, explanation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Union[str, Path]) -> str:
    """Compute SHA-256 of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_project_root(start: Optional[Union[str, Path]] = None) -> Path:
    """Locate the Inspectra-X project root containing the saved models."""
    base = Path(start).resolve() if start is not None else Path(__file__).resolve().parent
    for candidate in [base, *base.parents]:
        if (candidate / "Models" / "trained_models" / "random_forest_model.joblib").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing Models/trained_models/random_forest_model.joblib"
    )


def validate_prediction_frame(
    predictions: pd.DataFrame, expected_ids: Optional[Sequence[str]] = None
) -> Dict[str, object]:
    """Verify schema and integrity of a final prediction DataFrame."""
    if list(predictions.columns) != FINAL_PREDICTION_COLUMNS:
        raise ValueError(
            f"Prediction schema mismatch: {list(predictions.columns)} != {FINAL_PREDICTION_COLUMNS}"
        )
    if predictions[ID_COLUMN].isna().any():
        raise ValueError("Prediction ImageId contains missing values")
    if not predictions[ID_COLUMN].is_unique:
        raise ValueError("Prediction ImageId values are not unique")
    if expected_ids is not None and list(predictions[ID_COLUMN]) != list(expected_ids):
        raise ValueError("Prediction ImageId order/content does not match expected IDs")
    for cls in TARGET_COLUMNS:
        pred_vals = predictions[f"{cls}_Prediction"]
        prob_vals = predictions[f"{cls}_Probability"]
        if not set(pred_vals.unique()).issubset({0, 1}):
            raise ValueError(f"{cls}_Prediction is not binary")
        if not np.isfinite(prob_vals.to_numpy(dtype=float)).all():
            raise ValueError(f"{cls}_Probability contains non-finite values")
        if not prob_vals.between(0.0, 1.0).all():
            raise ValueError(f"{cls}_Probability is outside [0, 1]")
        # The frozen threshold 0.5 must match predict() outputs exactly.
        if not np.array_equal(pred_vals.to_numpy(dtype=int), (prob_vals.to_numpy(dtype=float) >= PREDICTION_THRESHOLD).astype(int)):
            raise ValueError(f"{cls}: predictions do not match threshold 0.5 on probabilities")
    if not predictions["Quality_Assessment"].isin(QUALITY_CATEGORIES).all():
        raise ValueError("Unknown Quality_Assessment category")
    expected_counts = predictions[[f"{c}_Prediction" for c in TARGET_COLUMNS]].sum(axis=1)
    expected_categories = expected_counts.map(lambda k: QUALITY_RULE_BY_COUNT[int(k)][1])
    if not np.array_equal(expected_categories.to_numpy(), predictions["Quality_Assessment"].to_numpy()):
        raise ValueError("Quality_Assessment does not match the frozen prediction-count rules")
    explanations = predictions["Assessment_Explanation"].astype(str)
    if not (explanations.str.len() > 20).all() or not explanations.str.startswith("QR").all():
        raise ValueError("Assessment_Explanation is missing or malformed")
    return {
        "Rows": int(len(predictions)),
        "Columns": int(predictions.shape[1]),
        "Unique_ImageIds": bool(predictions[ID_COLUMN].is_unique),
        "Binary_Predictions": True,
        "Probabilities_Finite_0_1": True,
        "Threshold_0.5_Consistent": True,
        "Categories_Valid_And_Rule_Consistent": True,
        "Explanations_Present": True,
    }


# ---------------------------------------------------------------------------
# Main reusable pipeline
# ---------------------------------------------------------------------------
class InspectraInferencePipeline:
    """Loads frozen traditional-ML artifacts and runs inference read-only."""

    def __init__(
        self,
        project_root: Optional[Union[str, Path]] = None,
        load_clustering: bool = True,
        verify_reference_hash: bool = True,
    ) -> None:
        self.project_root = find_project_root(project_root)
        self.feature_columns = list(FEATURE_COLUMNS)
        self.target_columns = list(TARGET_COLUMNS)
        self.threshold = PREDICTION_THRESHOLD

        self.rf_path = self.project_root / "Models" / "trained_models" / "random_forest_model.joblib"
        if not self.rf_path.is_file():
            raise FileNotFoundError(f"Missing Random Forest model: {self.rf_path}")
        self.model_sha256 = sha256_file(self.rf_path)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.model = joblib.load(self.rf_path)
        self.load_warnings = sorted(
            {f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught}
        )

        # Structural verification: exact feature count/order and multi-label shape.
        if int(self.model.n_features_in_) != len(FEATURE_COLUMNS):
            raise ValueError(f"Model expects {self.model.n_features_in_} features, not 15")
        if [str(f) for f in self.model.feature_names_in_] != FEATURE_COLUMNS:
            raise ValueError("Saved Random Forest feature order does not match the approved 15-feature order")
        if not bool(getattr(self.model, "multilabel_", False)):
            raise ValueError("Saved Random Forest is not multi-label")
        if int(self.model.n_classes_) != 4 or len(self.model.estimators_) != 4:
            raise ValueError("Saved Random Forest must expose four independent binary outputs")
        if list(self.model.classes_) != [0, 1, 2, 3]:
            raise ValueError(f"Unexpected model classes: {self.model.classes_}")

        # Frozen SSIM reference asset packaged with the pipeline.
        self.reference_path = self.project_root / REFERENCE_ASSET_RELATIVE_PATH
        if not self.reference_path.is_file():
            raise FileNotFoundError(f"Missing packaged SSIM reference asset: {self.reference_path}")
        self.reference_sha256 = sha256_file(self.reference_path)
        if verify_reference_hash and self.reference_sha256 != REFERENCE_IMAGE_SHA256:
            raise ValueError(
                "Packaged SSIM reference SHA-256 does not match the frozen Stage 4 reference: "
                f"{self.reference_sha256}"
            )
        reference_gray = cv2.imread(str(self.reference_path), cv2.IMREAD_UNCHANGED)
        if reference_gray is None or reference_gray.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH) or reference_gray.dtype != np.uint8:
            raise ValueError("Packaged SSIM reference is unreadable or has unexpected shape/dtype")
        self.reference_gray = reference_gray

        # Optional descriptive clustering component (never used by quality rules).
        self.clustering_available = False
        self.clustering_warnings: List[str] = []
        if load_clustering:
            self._load_clustering_artifacts()

    def _load_clustering_artifacts(self) -> None:
        clustering_dir = self.project_root / "Models" / "clustering"
        self.clustering_scaler_path = clustering_dir / "clustering_scaler.joblib"
        self.kmeans_path = clustering_dir / "kmeans_model.joblib"
        self.clustering_pca_path = clustering_dir / "clustering_pca.joblib"
        for path in [self.clustering_scaler_path, self.kmeans_path, self.clustering_pca_path]:
            if not path.is_file():
                raise FileNotFoundError(f"Missing clustering artifact: {path}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.clustering_scaler = joblib.load(self.clustering_scaler_path)
            self.kmeans_model = joblib.load(self.kmeans_path)
            self.clustering_pca = joblib.load(self.clustering_pca_path)
        self.clustering_warnings = sorted(
            {f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught}
        )
        if list(self.clustering_scaler.feature_names_in_) != FEATURE_COLUMNS:
            raise ValueError("Clustering scaler feature order mismatch")
        if int(self.kmeans_model.n_features_in_) != len(FEATURE_COLUMNS):
            raise ValueError("KMeans n_features_in_ mismatch")
        self.clustering_available = True

    @property
    def model_summary(self) -> Dict[str, object]:
        return {
            "model_type": type(self.model).__name__,
            "base_estimator": type(self.model.estimators_[0]).__name__,
            "n_estimators": int(len(self.model.estimators_)),
            "n_features_in": int(self.model.n_features_in_),
            "feature_order_exact": True,
            "multilabel": True,
            "n_classes": int(self.model.n_classes_),
            "threshold": self.threshold,
            "load_warnings": len(self.load_warnings),
            "model_sha256": self.model_sha256,
            "reference_image_id": REFERENCE_IMAGE_ID,
            "reference_sha256": self.reference_sha256,
        }

    # -- feature extraction ---------------------------------------------------
    def _coerce_feature_frame(
        self, features: Union[pd.DataFrame, np.ndarray], image_ids: Optional[Sequence[str]] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Return (X with approved feature column order, ImageId list)."""
        if isinstance(features, pd.DataFrame):
            missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
            if missing:
                raise ValueError(f"Feature table is missing required columns: {missing}")
            if ID_COLUMN in features.columns:
                ids = features[ID_COLUMN].astype(str).tolist()
            elif image_ids is not None:
                ids = [str(i) for i in image_ids]
            else:
                raise ValueError("Feature table must include ImageId or image_ids must be supplied")
            if len(ids) != len(features):
                raise ValueError("image_ids length does not match feature rows")
            X = features[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise").astype(np.float64).copy()
        else:
            X_arr = np.asarray(features, dtype=np.float64)
            if X_arr.ndim != 2 or X_arr.shape[1] != len(FEATURE_COLUMNS):
                raise ValueError(f"Expected feature array shape (n, 15), got {X_arr.shape}")
            if image_ids is None:
                raise ValueError("image_ids must be supplied when passing a numpy feature array")
            ids = [str(i) for i in image_ids]
            if len(ids) != X_arr.shape[0]:
                raise ValueError("image_ids length does not match feature rows")
            X = pd.DataFrame(X_arr, columns=FEATURE_COLUMNS)
        if len(ids) != len(set(ids)):
            raise ValueError("ImageId values must be unique")
        values = X.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Feature values contain NaN or infinite entries")
        return X, ids

    def extract_features_from_images(
        self,
        image_paths: Sequence[Union[str, Path]],
        image_ids: Optional[Sequence[str]] = None,
        max_workers: Optional[int] = None,
        progress_callback=None,
    ) -> pd.DataFrame:
        """Run Stage 3 preprocessing + Stage 4 feature extraction on raw images.

        Returns a feature DataFrame with ImageId + 15 columns in the approved order.
        """
        paths = [Path(p) for p in image_paths]
        if len(paths) == 0:
            raise ValueError("No image paths supplied")
        if image_ids is not None and len(image_ids) != len(paths):
            raise ValueError("image_ids length does not match image_paths")
        ids = [str(i) for i in image_ids] if image_ids is not None else [p.name for p in paths]
        if len(ids) != len(set(ids)):
            raise ValueError("ImageId values must be unique")

        workers = int(max_workers or min(8, os.cpu_count() or 1))
        workers = max(1, min(workers, len(paths)))
        results: Dict[int, Dict[str, object]] = {}
        failures: List[Tuple[str, str]] = []
        with _single_threaded_opencv():
            if workers == 1:
                for idx, (path, image_id) in enumerate(zip(paths, ids)):
                    try:
                        row, _ = _extract_features_from_raw_image_impl(path, self.reference_gray)
                        row[ID_COLUMN] = image_id
                        results[idx] = row
                    except Exception as exc:
                        failures.append((str(path), f"{type(exc).__name__}: {exc}"))
                    if progress_callback:
                        progress_callback(idx + 1, len(paths))
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_map = {
                        executor.submit(_extract_features_from_raw_image_impl, path, self.reference_gray): (idx, image_id)
                        for idx, (path, image_id) in enumerate(zip(paths, ids))
                    }
                    completed = 0
                    for future in as_completed(future_map):
                        idx, image_id = future_map[future]
                        try:
                            row, _ = future.result()
                            row[ID_COLUMN] = image_id
                            results[idx] = row
                        except Exception as exc:
                            failures.append((str(paths[idx]), f"{type(exc).__name__}: {exc}"))
                        completed += 1
                        if progress_callback:
                            progress_callback(completed, len(paths))

        if failures:
            preview = "; ".join(f"{p}: {err}" for p, err in failures[:5])
            raise RuntimeError(f"{len(failures)} image(s) failed feature extraction: {preview}")
        ordered_rows = [results[i] for i in range(len(paths))]
        feature_df = pd.DataFrame(ordered_rows, columns=[ID_COLUMN] + FEATURE_COLUMNS)
        return feature_df

    # -- inference ------------------------------------------------------------
    def predict_features(
        self,
        features: Union[pd.DataFrame, np.ndarray],
        image_ids: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Predict four binary defect labels, probabilities and quality category."""
        X, ids = self._coerce_feature_frame(features, image_ids)
        y_pred = np.asarray(self.model.predict(X), dtype=int)
        y_prob = np.asarray(self.model.predict_proba(X), dtype=float)
        if y_pred.shape != (len(X), 4) or y_prob.shape != (len(X), 4):
            raise ValueError(f"Unexpected model output shapes: {y_pred.shape}, {y_prob.shape}")
        if not set(np.unique(y_pred)).issubset({0, 1}):
            raise ValueError("Model predict() returned non-binary outputs")
        if not np.array_equal(y_pred, (y_prob >= self.threshold).astype(int)):
            raise ValueError("Model predict() is inconsistent with predict_proba() >= 0.5")

        output: Dict[str, object] = {ID_COLUMN: ids}
        for j, cls in enumerate(TARGET_COLUMNS):
            output[f"{cls}_Prediction"] = y_pred[:, j]
        for j, cls in enumerate(TARGET_COLUMNS):
            output[f"{cls}_Probability"] = y_prob[:, j]
        categories: List[str] = []
        explanations: List[str] = []
        for i in range(len(X)):
            _, category, explanation = assess_quality_from_prediction(y_pred[i], y_prob[i])
            categories.append(category)
            explanations.append(explanation)
        output["Quality_Assessment"] = categories
        output["Assessment_Explanation"] = explanations
        predictions = pd.DataFrame(output, columns=FINAL_PREDICTION_COLUMNS)
        validate_prediction_frame(predictions, expected_ids=ids)
        return predictions

    def predict_images(
        self,
        image_paths: Sequence[Union[str, Path]],
        image_ids: Optional[Sequence[str]] = None,
        max_workers: Optional[int] = None,
        progress_callback=None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """End-to-end raw-image inference; returns (features, predictions)."""
        features = self.extract_features_from_images(
            image_paths, image_ids=image_ids, max_workers=max_workers, progress_callback=progress_callback
        )
        predictions = self.predict_features(features)
        return features, predictions

    def apply_descriptive_clustering(self, features: pd.DataFrame) -> pd.DataFrame:
        """Assign optional descriptive clusters (not used by quality assessment).

        Column names intentionally start with 'Descriptive_' so downstream users
        cannot confuse cluster membership with a defect class or quality tier.
        """
        if not self.clustering_available:
            raise RuntimeError("Clustering artifacts were not loaded (load_clustering=True required)")
        X, ids = self._coerce_feature_frame(features)
        X_scaled = self.clustering_scaler.transform(X)
        cluster_ids = self.kmeans_model.predict(X_scaled).astype(int)
        pca_scores = self.clustering_pca.transform(X_scaled)
        return pd.DataFrame(
            {
                ID_COLUMN: ids,
                "Descriptive_Cluster_ID": cluster_ids,
                "Descriptive_PC1": pca_scores[:, 0],
                "Descriptive_PC2": pca_scores[:, 1],
            }
        )


def load_pipeline(project_root: Optional[Union[str, Path]] = None, load_clustering: bool = True) -> InspectraInferencePipeline:
    """Convenience factory returning a read-only pipeline instance."""
    return InspectraInferencePipeline(project_root=project_root, load_clustering=load_clustering)


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspectra-X traditional-ML inference pipeline (raw images or precomputed features)."
    )
    parser.add_argument("--project-root", type=str, default=None, help="Project root (auto-detected by default).")
    parser.add_argument("--features-csv", type=str, default=None, help="CSV containing ImageId and the 15 features.")
    parser.add_argument("--image-dir", type=str, default=None, help="Directory of raw 1600x256 BGR images.")
    parser.add_argument("--image-ids", nargs="+", default=None, help="Raw image filenames to process.")
    parser.add_argument("--image-ids-file", type=str, default=None, help="Text file listing raw image filenames, one per line.")
    parser.add_argument("--output-csv", type=str, required=True, help="Destination CSV for final predictions.")
    parser.add_argument("--clusters-output-csv", type=str, default=None, help="Optional separate CSV for descriptive clustering.")
    parser.add_argument("--workers", type=int, default=None, help="Worker threads for raw-image extraction (default: up to 8).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    pipeline = load_pipeline(project_root=args.project_root, load_clustering=bool(args.clusters_output_csv))

    if args.features_csv and (args.image_dir or args.image_ids or args.image_ids_file):
        parser.error("Use either --features-csv or raw-image inputs, not both")
    if args.features_csv:
        feature_frame = pd.read_csv(args.features_csv)
        predictions = pipeline.predict_features(feature_frame)
    else:
        if not args.image_dir:
            parser.error("--image-dir is required when --features-csv is not supplied")
        if args.image_ids:
            ids = [str(x) for x in args.image_ids]
        elif args.image_ids_file:
            ids = [line.strip() for line in Path(args.image_ids_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            parser.error("Supply --image-ids or --image-ids-file with --image-dir")
        paths = [Path(args.image_dir) / name for name in ids]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            parser.error(f"Missing raw image file(s): {missing[:5]}")
        feature_frame, predictions = pipeline.predict_images(paths, image_ids=ids, max_workers=args.workers)
        if args.clusters_output_csv:
            cluster_frame = pipeline.apply_descriptive_clustering(feature_frame)
            Path(args.clusters_output_csv).parent.mkdir(parents=True, exist_ok=True)
            cluster_frame.to_csv(args.clusters_output_csv, index=False)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"Saved {len(predictions):,} prediction rows to {output_path}")
    print("Quality category counts:", predictions["Quality_Assessment"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
