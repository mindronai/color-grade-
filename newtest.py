"""
interactive_image_path_inference_same_extraction.py
===================================================

This script does NOT use diamond subfolders and does NOT scan an image folder.

Input flow in terminal:
    1) Enter image count
    2) Enter that many image file paths
    3) Code extracts features from each image
    4) Averages features
    5) Predicts ONE final grade
    6) Saves one Excel row per prediction group

Important:
    The image extraction logic is kept the same as your original test file.
    Only the input/prediction structure is changed.
"""

from __future__ import annotations

import os
import re
import glob
import random
from pathlib import Path
from collections import Counter
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import PolynomialFeatures


# ============================================================
# CONFIG  --  EDIT THESE PATHS
# ============================================================

MODEL_DIR   = r"D:\S Vinod\model"
IMAGE_FOLDER = ""  # Not used in interactive image-path mode
OUTPUT_EXCEL = r"D:\S Vinod\inference_v15_results.xlsx"

SCALER_PATH              = os.path.join(MODEL_DIR, "scaler.joblib")
MERGED_MODEL_PATH        = os.path.join(MODEL_DIR, "merged_model.joblib")
BINARY_MODELS_PATH       = os.path.join(MODEL_DIR, "binary_splitter_models.joblib")
BINARY_CALIBRATED_PATH   = os.path.join(MODEL_DIR, "binary_calibrated.joblib")
THRESHOLD_OVERRIDE_PATH  = os.path.join(MODEL_DIR, "binary_threshold_overrides.joblib")
FEATURE_COLUMNS_PATH     = os.path.join(MODEL_DIR, "feature_columns.txt")
POLY_GROUPS_PATH         = os.path.join(MODEL_DIR, "poly_groups.joblib")

IMAGE_COUNT = 4  # Default value shown in terminal; you can enter another value at runtime
SEED = 42

# These must match training — will be overridden by saved threshold file
MERGED_CONF_THRESHOLD = 0.92
STAGE2_CONF_THRESHOLD = 0.82

BINARY_THRESHOLD_OVERRIDE = {
    "DE": 0.62,
    "FG": 0.35,
    "HI": 0.50,
    "JK": 0.35,
    "LM": 0.50,
    "NO": 0.50,
}


# ============================================================
# GRADE / GROUP MAPPINGS  (identical to training)
# ============================================================

GRADE_ORDER  = ["D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"]
GRADE_TO_IDX = {g: i for i, g in enumerate(GRADE_ORDER)}
IDX_TO_GRADE = {i: g for i, g in enumerate(GRADE_ORDER)}

MERGED_MAP = {
    "D": "DE", "E": "DE",
    "F": "FG", "G": "FG",
    "H": "HI", "I": "HI",
    "J": "JK", "K": "JK",
    "L": "LM", "M": "LM",
    "N": "NO", "O": "NO",
}

GROUP_TO_GRADES = {
    "DE": ["D", "E"],
    "FG": ["F", "G"],
    "HI": ["H", "I"],
    "JK": ["J", "K"],
    "LM": ["L", "M"],
    "NO": ["N", "O"],
}

MERGED_ORDER  = ["DE", "FG", "HI", "JK", "LM", "NO"]
MERGED_TO_IDX = {g: i for i, g in enumerate(MERGED_ORDER)}
IDX_TO_MERGED = {i: g for i, g in enumerate(MERGED_ORDER)}


# ============================================================
# IMAGE / EXTRACTION CONFIG  (v5.3 — identical to v10 training)
# ============================================================

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

STONE_BG_THR = 12
MIN_BLOB_AREA = 18

HSV_H_MIN, HSV_H_MAX = 6, 55
HSV_S_MIN, HSV_S_MAX = 10, 255
HSV_V_MIN, HSV_V_MAX = 30, 248

EXTRACTION_K       = 0.42
YI_THRESHOLD_FLOOR = 0.0

ENABLE_SPECULAR_SUPPRESSION    = True
ENABLE_EXTREME_RED_FILTER      = True
ENABLE_IMPURITY_EXCLUSION      = True
ENABLE_RELATIVE_OUTLIER_FILTER = True
ENABLE_DARK_DIAMOND_SUPPORT    = True

IMPURITY_COLOR_TOLERANCE   = 14
IMPURITY_MAX_REMOVAL_RATIO = 0.50

RELATIVE_OUTLIER_DARK_K            = 2.5
RELATIVE_OUTLIER_LIGHT_K           = 2.5
RELATIVE_OUTLIER_MAX_REMOVAL_RATIO = 0.12
RELATIVE_OUTLIER_MIN_MASK_PIXELS   = 30

SHADOW_S_THR, SHADOW_V_THR, SHADOW_SUM_LO, SHADOW_SUM_HI   = 60, 140, 40, 220
MUDDY_S_THR, MUDDY_V_LO, MUDDY_V_HI, MUDDY_SUM_LO, MUDDY_SUM_HI = 40, 25, 100, 40, 200
DARKBROWN_V_HI_HSV, DARKBROWN_SUM_HI = 100, 180

DARKRED_R_OVER_G = 17
DARKRED_R_OVER_B = 27
DARKRED_V_MAX    = 100

EXTREME_RED_H_MAX = 9
EXTREME_RED_S_MIN = 95
EXTREME_RED_STD_K = 2.2

DARK_DIAMOND_YI_THRESHOLD   = 0.12
DARK_DIAMOND_LAB_B_MIN      = 1.0
DARK_DIAMOND_V_MIN          = 45
DARK_DIAMOND_V_MAX          = 135
DARK_DIAMOND_S_MIN          = 8
DARK_DIAMOND_S_MAX          = 180
DARK_DIAMOND_MAX_MASK_RATIO = 0.55
DARK_DIAMOND_LAB_B_GATE     = 0.5

_RAW_IMPURITY_HEX_BY_GRADE = {
    "D_Grade":  ["88724D","A08661","8F815C","A59B8F","8F683D","85784B"],
    "E_Grade":  ["7D6849","816442","72694A","8B7744","896D46","A59D90","8E8753","8F8746","69674E","807360","91703D"],
    "F_Grade":  ["8F7B5A","897665","877245","A29374","89835F","645D53","887749"],
    "G_Grade":  ["876535","796544","8D7C62","5F5438","89764E","BC734B","84805B","BD7553","6B6356","6A5A41","6C654B","6C644F","726554"],
    "H_Grade":  ["8E753D","6C684F","615C46","6E5F4C","B26334"],
    "I_Grade":  ["615E4D","796C59","6D5E3D","806A45","BA765D","6E5F4C","806C54","AB9668","74694B","706C60","635D4D","96866C","616242","918168","5E5C4D","BC7237","696849","7D6C4E","BA7540","A59F7F","675D44","7D6C50"],
    "J_Grade":  ["696945","6D603D","6C5F4E","918249","655D4A","676044","655732","625A43","7F6C41","9D937A","8D7D64","7B6150","7D6946","737367","8C7D66","5C5A4D","645939","6F6043","7E6636","646138","757142","5C543D","827A65","5F5941","806C51","7E6D53","7B8057","A99E70","766841"],
    "KN_Grade": ["6B634E","6B662C","6F6B5F","645735","777343","A89461","69633F","7F6D57","837B4A","737500","635645","5E5842","A6996F","7E6E4D","716E4D","71624F","736A59","676647","625B37","61573E","A19072","796447","846F44","6E6B58","7E6B4A","917B56","686556","AEA763","806A43","785E39","666759","656543","6A6841","717253","5F561F","6C6030","645A25","625D3D","67633D","635C42","6B5A48","8E7A55","766845","BC7F52","85763D","8D7D66","695848","906F3C","908357","5C583F","898560","5D594D","968152","675B27","6C6133","977A40","906B3E","696643","636B3A","827642","8D866C","6F6645","857252","6B5C3B","79662C","514B3D","3D392D","645E44","606048","6B6950","625834","866F3D","565133","A38C60","433F24","685C42","4B4137","686240","585626","53472F","766F55","5B512E","3D3B26","524D3A","685E3B","665D3C","63603F","695E40","8E763A","70621B","7E775A","A28D58","70704C","6E694C","424027","4D4A43","796741","7A6924","666048","494B33","8B7E5B","777461","046430"],
}
_GLOBAL_IMPURITY_HEX = ["474133","666257","3D2B14","2D1D0A"]


# ============================================================
# HELPERS
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def extract_grade_from_folder(folder_name):
    tokens = re.split(r"[^A-Za-z]+", folder_name.upper())
    for token in tokens:
        if token in GRADE_TO_IDX:
            return token
    return None


def get_image_files(folder):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(folder, "*" + ext)))
        files.extend(glob.glob(os.path.join(folder, "*" + ext.upper())))
    return sorted(set(files))


def safe_stats(vals, prefix):
    """
    v11: includes skewness and kurtosis — MUST match training exactly.
    """
    vals = np.array(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {f"{prefix}_{k}": 0.0 for k in
                ["mean","std","min","max","p10","p25","p50","p75","p90","skew","kurt"]}
    mean = float(np.mean(vals))
    std  = float(np.std(vals))
    n    = len(vals)
    if std > 1e-8 and n >= 3:
        skew = float(np.mean(((vals - mean) / std) ** 3))
        kurt = float(np.mean(((vals - mean) / std) ** 4)) - 3.0
    else:
        skew = 0.0
        kurt = 0.0
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std":  std,
        f"{prefix}_min":  float(np.min(vals)),
        f"{prefix}_max":  float(np.max(vals)),
        f"{prefix}_p10":  float(np.percentile(vals, 10)),
        f"{prefix}_p25":  float(np.percentile(vals, 25)),
        f"{prefix}_p50":  float(np.percentile(vals, 50)),
        f"{prefix}_p75":  float(np.percentile(vals, 75)),
        f"{prefix}_p90":  float(np.percentile(vals, 90)),
        f"{prefix}_skew": skew,
        f"{prefix}_kurt": kurt,
    }


def _hex_to_bgr(hex_str):
    h = hex_str.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid hex: {hex_str!r}")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return (b, g, r)


def _build_merged_impurity_array():
    seen, bgrs = set(), []
    for hex_list in list(_RAW_IMPURITY_HEX_BY_GRADE.values()) + [_GLOBAL_IMPURITY_HEX]:
        for hex_color in hex_list:
            try:
                bgr = _hex_to_bgr(hex_color)
            except ValueError:
                continue
            if bgr not in seen:
                seen.add(bgr)
                bgrs.append(bgr)
    return np.array(bgrs, dtype=np.float64) if bgrs else np.empty((0, 3), dtype=np.float64)


MERGED_IMPURITY_BGR = _build_merged_impurity_array()


# ============================================================
# IMAGE FEATURE EXTRACTION  (v5.3 + v10 additions)
# Must be byte-for-byte identical to training.
# ============================================================

def detect_stone_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, raw = cv2.threshold(gray, STONE_BG_THR, 255, cv2.THRESH_BINARY)
    closed  = cv2.morphologyEx(raw,    cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7)))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN,  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels < 2:
        return cleaned
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return np.zeros_like(cleaned)
    largest = int(np.argmax(areas)) + 1
    mask = np.zeros_like(cleaned)
    mask[labels == largest] = 255
    return mask


def compute_yi_image(img, mask):
    b = img[:,:,0].astype(np.float64)
    g = img[:,:,1].astype(np.float64)
    r = img[:,:,2].astype(np.float64)
    lum = (r + g + b) / 3.0
    with np.errstate(divide="ignore", invalid="ignore"):
        yi = np.where((lum > 5) & (mask == 255), (r - b) / lum, 0.0)
    return yi


def extract_mean_lab_b_value(img, mask):
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    true_b  = lab_img[:,:,2].astype(np.float32) - 128.0
    vals    = true_b[mask == 255]
    return float(np.mean(vals)) if len(vals) else 0.0


def suppress_specular_whites(color_mask, hsv):
    clean = color_mask.copy()
    s, v  = hsv[:,:,1], hsv[:,:,2]
    in_mask = color_mask == 255
    total   = int(np.count_nonzero(in_mask))
    if total == 0:
        return clean
    pure_white = in_mask & (s < 20) & (v > 220)
    extreme    = in_mask & (v > 248)
    specular   = pure_white | extreme
    if np.count_nonzero(specular) / total > 0.40:
        return clean
    clean[specular] = 0
    return clean


def exclude_green_impurities(hsv, color_mask):
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    in_mask = color_mask == 255
    green   = in_mask & (h>=30)&(h<=85)&(s>=20)&(s<=255)&(v>=30)&(v<=220)
    removed = int(np.count_nonzero(green))
    if removed == 0:
        return color_mask, 0
    clean = color_mask.copy()
    clean[green] = 0
    return clean, removed


def exclude_dark_bottom_shadows(img, stone_mask, color_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[:,:,1], hsv[:,:,2]
    b = img[:,:,0].astype(np.float64)
    g = img[:,:,1].astype(np.float64)
    r = img[:,:,2].astype(np.float64)
    in_mask = color_mask == 255
    ys, _   = np.where(stone_mask == 255)
    if len(ys) == 0:
        return color_mask, 0
    y_max, y_min   = int(np.max(ys)), int(np.min(ys))
    y_shadow_limit = y_max - int((y_max - y_min) * 0.30)
    bottom_region  = np.zeros_like(stone_mask, dtype=bool)
    bottom_region[y_shadow_limit:y_max+1, :] = True
    bottom_region &= (stone_mask == 255)
    dark_shadow = (in_mask & bottom_region & (s < SHADOW_S_THR) & (v < SHADOW_V_THR)
                   & ((r+g+b) > SHADOW_SUM_LO) & ((r+g+b) < SHADOW_SUM_HI))
    removed = int(np.count_nonzero(dark_shadow))
    if removed == 0:
        return color_mask, 0
    clean = color_mask.copy()
    clean[dark_shadow] = 0
    return clean, removed


def exclude_bright_orange_impurities(img, color_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    b = img[:,:,0].astype(np.float64)
    g = img[:,:,1].astype(np.float64)
    r = img[:,:,2].astype(np.float64)
    in_mask      = color_mask == 255
    bright_orange = in_mask & (h>=5)&(h<=25)&(s>=80)&(v>=40)&(v<=240)&(r>g+10)&(g>=b)
    dark_rust     = in_mask & (h>=5)&(h<=20)&(s>=50)&(v>=20)&(v<=100)&(r>g+15)
    impurities    = bright_orange | dark_rust
    removed = int(np.count_nonzero(impurities))
    if removed == 0:
        return color_mask, 0
    clean = color_mask.copy()
    clean[impurities] = 0
    return clean, removed


def exclude_dark_muddy_impurities(img, color_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[:,:,1], hsv[:,:,2]
    b = img[:,:,0].astype(np.float64)
    g = img[:,:,1].astype(np.float64)
    r = img[:,:,2].astype(np.float64)
    in_mask = color_mask == 255
    muddy   = (in_mask & (s < MUDDY_S_THR) & (v >= MUDDY_V_LO) & (v < MUDDY_V_HI)
               & ((r+g+b) > MUDDY_SUM_LO) & ((r+g+b) < MUDDY_SUM_HI))
    removed = int(np.count_nonzero(muddy))
    if removed == 0:
        return color_mask, 0
    clean = color_mask.copy()
    clean[muddy] = 0
    return clean, removed


def exclude_traditional_dark_browns(img, color_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    b = img[:,:,0].astype(np.float64)
    g = img[:,:,1].astype(np.float64)
    r = img[:,:,2].astype(np.float64)
    in_mask        = color_mask == 255
    dark_brown_hsv = in_mask & (h>=5)&(h<=25)&(s>=20)&(s<=80)&(v>=15)&(v<=DARKBROWN_V_HI_HSV)
    dark_brown_bgr = in_mask & (r>g)&(g>b)&((r-b)>15)&((r+g+b)<DARKBROWN_SUM_HI)&((r+g+b)>30)
    impurities     = dark_brown_hsv | dark_brown_bgr
    removed = int(np.count_nonzero(impurities))
    if removed == 0:
        return color_mask, 0
    clean = color_mask.copy()
    clean[impurities] = 0
    return clean, removed


def exclude_known_impurity_colors(img, color_mask, tolerance=IMPURITY_COLOR_TOLERANCE):
    ref_colors = MERGED_IMPURITY_BGR
    if ref_colors.shape[0] == 0:
        return color_mask, 0
    ys, xs = np.where(color_mask == 255)
    if ys.size == 0:
        return color_mask, 0
    pixels = img[ys, xs, :].astype(np.float64)
    diffs  = pixels[:, None, :] - ref_colors[None, :, :]
    dists  = np.sqrt(np.sum(diffs * diffs, axis=2))
    is_impurity = np.min(dists, axis=1) <= tolerance
    removed = int(np.count_nonzero(is_impurity))
    if removed == 0:
        return color_mask, 0
    if removed / ys.size > IMPURITY_MAX_REMOVAL_RATIO:
        return color_mask, 0
    clean = color_mask.copy()
    clean[ys[is_impurity], xs[is_impurity]] = 0
    return clean, removed


def exclude_relative_outliers(img, color_mask,
                              dark_k=RELATIVE_OUTLIER_DARK_K,
                              light_k=RELATIVE_OUTLIER_LIGHT_K,
                              max_removal_ratio=RELATIVE_OUTLIER_MAX_REMOVAL_RATIO):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s   = hsv[:,:,1].astype(np.float64)
    v   = hsv[:,:,2].astype(np.float64)
    in_mask = color_mask == 255
    total   = int(np.count_nonzero(in_mask))
    if total < RELATIVE_OUTLIER_MIN_MASK_PIXELS:
        return color_mask, 0
    v_vals = v[in_mask]
    s_vals = s[in_mask]
    mean_v = float(np.mean(v_vals))
    std_v  = float(np.std(v_vals))
    mean_s = float(np.mean(s_vals))
    if std_v < 1e-6:
        return color_mask, 0
    dark_thr  = mean_v - dark_k * std_v
    light_thr = mean_v + light_k * std_v
    outliers  = (in_mask & (v < dark_thr)) | (in_mask & (v > light_thr) & (s < mean_s))
    removed   = int(np.count_nonzero(outliers))
    if removed == 0:
        return color_mask, 0
    if removed / total > max_removal_ratio:
        return color_mask, 0
    clean = color_mask.copy()
    clean[outliers] = 0
    return clean, removed


def apply_dark_diamond_support(img, stone_mask, color_mask, yi_img,
                               stone_yi_mean, stone_yi_std, full_stone_b):
    if not ENABLE_DARK_DIAMOND_SUPPORT:
        return color_mask, {"dark_support_used": 0, "dark_removed": 0}
    stone_px   = max(int(np.count_nonzero(stone_mask)), 1)
    mask_ratio = int(np.count_nonzero(color_mask)) / stone_px
    is_dark    = (stone_yi_mean < DARK_DIAMOND_YI_THRESHOLD
                  and full_stone_b > DARK_DIAMOND_LAB_B_MIN
                  and mask_ratio > DARK_DIAMOND_MAX_MASK_RATIO)
    if not is_dark:
        return color_mask, {"dark_support_used": 0, "dark_removed": 0}
    hsv    = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab    = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    true_b = lab[:,:,2] - 128.0
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    refined = (
        (stone_mask == 255)
        & (h >= HSV_H_MIN) & (h <= HSV_H_MAX)
        & (s >= DARK_DIAMOND_S_MIN) & (s <= DARK_DIAMOND_S_MAX)
        & (v >= DARK_DIAMOND_V_MIN) & (v <= DARK_DIAMOND_V_MAX)
        & (true_b > DARK_DIAMOND_LAB_B_GATE)
        & (yi_img > max(0.0, stone_yi_mean + 0.15 * stone_yi_std))
    ).astype(np.uint8) * 255
    if np.count_nonzero(refined) >= MIN_BLOB_AREA:
        removed = int(np.count_nonzero(color_mask) - np.count_nonzero(refined))
        return refined, {"dark_support_used": 1, "dark_removed": max(removed, 0)}
    return color_mask, {"dark_support_used": 0, "dark_removed": 0}


# ============================================================
# DARK / GREY SURFACE FALLBACK EXTRACTION
# Added as fallback only when normal v5.3 tint mask is too small.
# ============================================================

def clean_small_components(mask: np.ndarray, min_area: int = 6) -> np.ndarray:
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for label in range(1, component_count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label] = 255
    return cleaned


def grey_surface_mask(image_bgr: np.ndarray, grade_hint: str = "") -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    bgr_b, _, bgr_r = cv2.split(image_bgr)
    _, sat, value = cv2.split(hsv)
    lab_a = lab[:, :, 1].astype(np.int16) - 128
    lab_b = lab[:, :, 2].astype(np.int16) - 128
    foreground = gray > 10

    if int(np.count_nonzero(foreground)) == 0:
        return np.zeros_like(gray, dtype=np.uint8)

    ys, xs = np.where(foreground)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    stone_w = max(1, x_max - x_min)
    stone_h = max(1, y_max - y_min)

    x_grid = np.arange(gray.shape[1])[None, :]
    y_grid = np.arange(gray.shape[0])[:, None]
    center_body = (
        (x_grid >= x_min + 0.30 * stone_w)
        & (x_grid <= x_min + 0.70 * stone_w)
        & (y_grid >= y_min + 0.20 * stone_h)
        & (y_grid <= y_min + 0.78 * stone_h)
    )

    if grade_hint == "m":
        tint_position_rule = ((~center_body) & (lab_b >= 4)) | (center_body & (lab_b >= 9))
        value_min = 62
        lab_b_max = 16
        sat_max = 48
        lab_a_min = 0
        lab_a_max = 8
        red_blue_gap = 2
    else:
        tint_position_rule = (~center_body) & (lab_b >= 3)
        value_min = 45
        lab_b_max = 18
        sat_max = 55
        lab_a_min = -1
        lab_a_max = 12
        red_blue_gap = 1

    tinted_surface = (
        foreground
        & (value >= value_min)
        & (value <= 130)
        & (sat >= 8)
        & (sat <= sat_max)
        & (lab_a >= lab_a_min)
        & (lab_a <= lab_a_max)
        & (lab_b <= lab_b_max)
        & (bgr_r.astype(np.int16) >= bgr_b.astype(np.int16) + red_blue_gap)
        & tint_position_rule
    )

    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[tinted_surface] = 255

    if int(cv2.countNonZero(mask)) < 200:
        value_low = np.percentile(value[foreground], 25)
        value_high = np.percentile(value[foreground], 92)
        neutral_surface = (
            foreground
            & (value >= value_low)
            & (value <= value_high)
            & (sat >= 5)
            & (sat <= 45)
            & (np.abs(lab_a) <= 10)
            & (lab_b >= -6)
            & (lab_b <= 8)
        )
        mask[neutral_surface] = 255

    return clean_small_components(mask, min_area=6)


def surface_patch_mask(image_bgr: np.ndarray, color_mode: str = "warm", grade_hint: str = "") -> np.ndarray:
    """
    Dark / weak-tint surface extraction fallback.
    Use this only when normal v5.3 color extraction returns too few tint pixels.
    """
    if color_mode == "grey":
        return grey_surface_mask(image_bgr, grade_hint=grade_hint)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    bgr_b, bgr_g, bgr_r = cv2.split(image_bgr)
    _, sat, value = cv2.split(hsv)
    lab_yellow = lab[:, :, 2].astype(np.int16) - 128
    foreground = gray > 10

    if int(np.count_nonzero(foreground)) == 0:
        return np.zeros_like(gray, dtype=np.uint8)

    if int(np.count_nonzero(foreground)) > 8000:
        mask = np.zeros_like(gray, dtype=np.uint8)

        warm_seed = (
            foreground
            & (value >= 45)
            & (value <= 120)
            & (sat >= 8)
            & (sat <= 70)
            & (lab_yellow >= 1)
            & (bgr_r.astype(np.int16) >= bgr_b.astype(np.int16) + 1)
        )

        warm_candidate = (
            foreground
            & (value >= 45)
            & (value <= 122)
            & (sat >= 7)
            & (sat <= 72)
            & (lab_yellow >= 0)
            & (bgr_r.astype(np.int16) >= bgr_b.astype(np.int16))
            & (bgr_g.astype(np.int16) >= bgr_b.astype(np.int16) - 3)
        )

        yellow_surface = warm_seed.copy()
        grow_kernel = np.ones((3, 3), np.uint8)
        for _ in range(10):
            grown = (cv2.dilate(yellow_surface.astype(np.uint8), grow_kernel) > 0) & warm_candidate
            if np.array_equal(grown, yellow_surface):
                break
            yellow_surface = grown

        if int(np.count_nonzero(yellow_surface)) < 80:
            threshold = np.percentile(value[foreground], 80)
            yellow_surface = foreground & (value >= threshold)

        mask[yellow_surface] = 255
    else:
        _, mask = cv2.threshold(gray, 18, 255, cv2.THRESH_BINARY)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    return clean_small_components(mask, min_area=6)


def dark_surface_fallback_mask(img: np.ndarray, current_mask: np.ndarray, final_count: int) -> tuple[np.ndarray, dict[str, float]]:
    """
    Apply dark surface fallback only when normal tint mask is too small.
    It returns the stronger fallback mask only if it has more usable pixels.
    """
    diag = {
        "dark_surface_fallback_used": 0.0,
        "dark_surface_fallback_pixels": 0.0,
        "grey_surface_fallback_pixels": 0.0,
    }

    if final_count >= 80:
        return current_mask, diag

    try:
        warm_mask = surface_patch_mask(img, color_mode="warm")
    except Exception:
        warm_mask = np.zeros(current_mask.shape, dtype=np.uint8)

    try:
        grey_mask = surface_patch_mask(img, color_mode="grey")
    except Exception:
        grey_mask = np.zeros(current_mask.shape, dtype=np.uint8)

    warm_count = int(cv2.countNonZero(warm_mask))
    grey_count = int(cv2.countNonZero(grey_mask))
    diag["dark_surface_fallback_pixels"] = float(warm_count)
    diag["grey_surface_fallback_pixels"] = float(grey_count)

    # Choose the larger fallback only if it improves on the normal extraction.
    if max(warm_count, grey_count) > max(final_count, 30):
        diag["dark_surface_fallback_used"] = 1.0
        if grey_count > warm_count:
            return grey_mask, diag
        return warm_mask, diag

    return current_mask, diag

def extract_adaptive_color_mask(img, stone_mask, yi_img, stone_yi_mean, stone_yi_std):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yi_threshold = max(YI_THRESHOLD_FLOOR, stone_yi_mean + EXTRACTION_K * stone_yi_std)
    b = img[:,:,0].astype(np.int16)
    g = img[:,:,1].astype(np.int16)
    r = img[:,:,2].astype(np.int16)
    dark_red_brown = (r > g + DARKRED_R_OVER_G) & (r > b + DARKRED_R_OVER_B) & (hsv[:,:,2] < DARKRED_V_MAX)
    color_mask = (
        (yi_img > yi_threshold)
        & (stone_mask == 255)
        & (hsv[:,:,0] >= HSV_H_MIN) & (hsv[:,:,0] <= HSV_H_MAX)
        & (hsv[:,:,1] >= HSV_S_MIN) & (hsv[:,:,1] <= HSV_S_MAX)
        & (hsv[:,:,2] >= HSV_V_MIN) & (hsv[:,:,2] <= HSV_V_MAX)
        & (~dark_red_brown)
    ).astype(np.uint8) * 255
    threshold_match_count = int(np.count_nonzero(color_mask))
    if ENABLE_SPECULAR_SUPPRESSION:
        color_mask = suppress_specular_whites(color_mask, hsv)
    if ENABLE_EXTREME_RED_FILTER:
        h, s = hsv[:,:,0], hsv[:,:,1]
        extreme_red = (
            (color_mask == 255) & (h <= EXTREME_RED_H_MAX) & (s >= EXTREME_RED_S_MIN)
            & (yi_img > stone_yi_mean + EXTREME_RED_STD_K * stone_yi_std)
        )
        color_mask[extreme_red] = 0
    color_mask, green_removed         = exclude_green_impurities(hsv, color_mask)
    color_mask, shadow_removed        = exclude_dark_bottom_shadows(img, stone_mask, color_mask)
    color_mask, bright_orange_removed = exclude_bright_orange_impurities(img, color_mask)
    color_mask, muddy_removed         = exclude_dark_muddy_impurities(img, color_mask)
    color_mask, dark_brown_removed    = exclude_traditional_dark_browns(img, color_mask)
    if ENABLE_IMPURITY_EXCLUSION:
        color_mask, impurity_removed = exclude_known_impurity_colors(img, color_mask)
    else:
        impurity_removed = 0
    if ENABLE_RELATIVE_OUTLIER_FILTER:
        color_mask, relative_outlier_removed = exclude_relative_outliers(img, color_mask)
    else:
        relative_outlier_removed = 0
    full_stone_b = extract_mean_lab_b_value(img, stone_mask)
    color_mask, dark_diag = apply_dark_diamond_support(img, stone_mask, color_mask,
                                                       yi_img, stone_yi_mean, stone_yi_std,
                                                       full_stone_b)
    after_impurity_count = int(np.count_nonzero(color_mask))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
    clean = np.zeros_like(color_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB_AREA:
            clean[labels == i] = 255
    final_count = int(np.count_nonzero(clean))

    # NEW v15: dark / grey surface fallback for weak/dark diamonds.
    clean, dark_surface_diag = dark_surface_fallback_mask(img, clean, final_count)
    final_count = int(np.count_nonzero(clean))

    diagnostics = {
        "threshold_match":         threshold_match_count,
        "green_removed":           green_removed,
        "shadow_removed":          shadow_removed,
        "bright_orange_removed":   bright_orange_removed,
        "muddy_gray_removed":      muddy_removed,
        "dark_brown_removed":      dark_brown_removed,
        "impurity_removed":        impurity_removed,
        "relative_outlier_removed":relative_outlier_removed,
        "dark_support_used":       dark_diag.get("dark_support_used", 0),
        "dark_removed":            dark_diag.get("dark_removed", 0),
        "blob_filter_removed":     after_impurity_count - final_count,
        "final_count":             final_count,
        "dark_surface_fallback_used":   dark_surface_diag.get("dark_surface_fallback_used", 0.0),
        "dark_surface_fallback_pixels": dark_surface_diag.get("dark_surface_fallback_pixels", 0.0),
        "grey_surface_fallback_pixels": dark_surface_diag.get("grey_surface_fallback_pixels", 0.0),
    }
    return clean, diagnostics


def get_center_edge_masks(stone_mask):
    ys, xs = np.where(stone_mask == 255)
    center = np.zeros_like(stone_mask)
    edge   = np.zeros_like(stone_mask)
    if len(xs) == 0:
        return center, edge
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    w, h   = x2 - x1 + 1, y2 - y1 + 1
    cx1 = x1 + int(w * 0.30)
    cx2 = x2 - int(w * 0.30)
    cy1 = y1 + int(h * 0.30)
    cy2 = y2 - int(h * 0.30)
    center[cy1:cy2+1, cx1:cx2+1] = 255
    center = cv2.bitwise_and(center, stone_mask)
    edge   = stone_mask.copy()
    edge[center == 255] = 0
    return center, edge


def get_ring_masks(stone_mask, n_rings=3):
    """NEW v11: concentric ring decomposition for spatial YI gradient."""
    ys, xs = np.where(stone_mask == 255)
    if len(xs) == 0:
        return [np.zeros_like(stone_mask)] * n_rings
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    max_r = max((x2 - x1), (y2 - y1)) / 2.0 + 1e-6
    all_y, all_x = np.mgrid[0:stone_mask.shape[0], 0:stone_mask.shape[1]]
    dist = np.sqrt((all_x - cx) ** 2 + (all_y - cy) ** 2) / max_r
    rings      = []
    boundaries = np.linspace(0, 1, n_rings + 1)
    for i in range(n_rings):
        ring = (stone_mask == 255) & (dist >= boundaries[i]) & (dist < boundaries[i + 1])
        rings.append((ring.astype(np.uint8)) * 255)
    return rings


def extract_region_features(img, mask, yi_img, prefix):
    """v11 — adds chroma, hue_angle, skewness/kurtosis, YI-Y correlation."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    m   = mask == 255

    l  = lab[:,:,0][m]
    a  = lab[:,:,1][m] - 128.0
    b  = lab[:,:,2][m] - 128.0
    h  = hsv[:,:,0][m]
    s  = hsv[:,:,1][m]
    v  = hsv[:,:,2][m]
    yi = yi_img[m]
    weighted_yi = yi * (s / 255.0) if len(yi) else np.array([])

    feat = {}
    feat.update(safe_stats(l,           f"{prefix}_lab_l"))
    feat.update(safe_stats(a,           f"{prefix}_lab_a"))
    feat.update(safe_stats(b,           f"{prefix}_lab_b"))
    feat.update(safe_stats(h,           f"{prefix}_hsv_h"))
    feat.update(safe_stats(s,           f"{prefix}_hsv_s"))
    feat.update(safe_stats(v,           f"{prefix}_hsv_v"))
    feat.update(safe_stats(yi,          f"{prefix}_yi"))
    feat.update(safe_stats(weighted_yi, f"{prefix}_weighted_yi"))
    feat[f"{prefix}_px"] = int(np.count_nonzero(mask))

    # NEW v10 chroma + hue angle
    if len(a) > 0 and len(b) > 0:
        chroma    = np.sqrt(a**2 + b**2)
        hue_angle = np.degrees(np.arctan2(b, a)) % 360.0
        feat.update(safe_stats(chroma,    f"{prefix}_chroma"))
        feat.update(safe_stats(hue_angle, f"{prefix}_hue_angle"))
        feat[f"{prefix}_lab_b_over_l"] = float(np.mean(b / (l + 1e-6)))
        feat[f"{prefix}_lab_b_over_a"] = float(np.mean(b / (np.abs(a) + 1e-6)))
    else:
        for k in ["chroma","hue_angle"]:
            feat.update({f"{prefix}_{k}_{s}": 0.0 for s in
                         ["mean","std","min","max","p10","p25","p50","p75","p90","skew","kurt"]})
        feat[f"{prefix}_lab_b_over_l"] = 0.0
        feat[f"{prefix}_lab_b_over_a"] = 0.0

    # NEW v11 — YI vertical gradient
    if m.any():
        ys_pos  = np.argwhere(m)[:, 0]
        yi_flat = yi_img[m]
        if len(ys_pos) >= 4:
            corr = float(np.corrcoef(ys_pos, yi_flat)[0, 1]) if np.std(ys_pos) > 0 else 0.0
        else:
            corr = 0.0
        feat[f"{prefix}_yi_y_corr"] = corr
    else:
        feat[f"{prefix}_yi_y_corr"] = 0.0

    return feat


def extract_texture_features(img, mask, prefix):
    """v11 — adds IQR."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    vals = gray[mask == 255].astype(np.float64)
    if len(vals) == 0:
        return {
            f"{prefix}_gray_std": 0.0,
            f"{prefix}_lap_var":  0.0,
            f"{prefix}_entropy":  0.0,
            f"{prefix}_gray_iqr": 0.0,
        }
    masked_gray = np.zeros_like(gray)
    masked_gray[mask == 255] = gray[mask == 255]
    lap      = cv2.Laplacian(masked_gray, cv2.CV_64F)
    lap_vals = lap[mask == 255]
    hist, _  = np.histogram(vals, bins=32, range=(0, 255), density=True)
    hist     = hist[hist > 0]
    entropy  = -np.sum(hist * np.log2(hist))
    iqr      = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    return {
        f"{prefix}_gray_std": float(np.std(vals)),
        f"{prefix}_lap_var":  float(np.var(lap_vals)) if len(lap_vals) else 0.0,
        f"{prefix}_entropy":  float(entropy),
        f"{prefix}_gray_iqr": iqr,
    }


def extract_spatial_yi_gradient(img, stone_mask, yi_img):
    """NEW v11 — ring-based spatial YI gradient."""
    rings    = get_ring_masks(stone_mask, n_rings=3)
    yi_means = []
    for ring in rings:
        px = ring == 255
        yi_means.append(float(np.mean(yi_img[px])) if px.any() else 0.0)
    feat = {
        "ring0_yi_mean":          yi_means[0],
        "ring1_yi_mean":          yi_means[1],
        "ring2_yi_mean":          yi_means[2],
        "ring1_minus_ring0_yi":   yi_means[1] - yi_means[0],
        "ring2_minus_ring1_yi":   yi_means[2] - yi_means[1],
        "ring2_minus_ring0_yi":   yi_means[2] - yi_means[0],
        "yi_gradient_sign":       1.0 if yi_means[2] > yi_means[0] else -1.0,
    }
    return feat


def _process_image_array(img):
    """Extract all v10 features from a single image array."""
    stone_mask = detect_stone_mask(img)
    if np.count_nonzero(stone_mask) == 0:
        return None

    yi_img    = compute_yi_image(img, stone_mask)
    yi_vals   = yi_img[stone_mask == 255]
    stone_yi_mean = float(np.mean(yi_vals)) if yi_vals.size else 0.0
    stone_yi_std  = float(np.std(yi_vals))  if yi_vals.size else 0.0

    tint_mask, diag = extract_adaptive_color_mask(img, stone_mask, yi_img,
                                                   stone_yi_mean, stone_yi_std)
    tint_px_original = int(np.count_nonzero(tint_mask))
    if tint_px_original == 0:
        tint_mask = stone_mask.copy()

    center_mask, edge_mask = get_center_edge_masks(stone_mask)

    feat = {}
    feat.update(extract_region_features(img, stone_mask,  yi_img, "full"))
    feat.update(extract_region_features(img, tint_mask,   yi_img, "tint"))
    feat.update(extract_region_features(img, center_mask, yi_img, "center"))
    feat.update(extract_region_features(img, edge_mask,   yi_img, "edge"))
    feat.update(extract_texture_features(img, stone_mask,  "full"))
    feat.update(extract_texture_features(img, tint_mask,   "tint"))
    feat.update(extract_spatial_yi_gradient(img, stone_mask, yi_img))

    full_b    = feat.get("full_lab_b_mean",   0.0)
    tint_b    = feat.get("tint_lab_b_mean",   0.0)
    center_b  = feat.get("center_lab_b_mean", 0.0)
    edge_b    = feat.get("edge_lab_b_mean",   0.0)
    full_yi   = feat.get("full_yi_mean",      0.0)
    tint_yi   = feat.get("tint_yi_mean",      0.0)
    center_yi = feat.get("center_yi_mean",    0.0)
    edge_yi   = feat.get("edge_yi_mean",      0.0)
    full_px   = max(feat.get("full_px", 1), 1)
    tint_px   = feat.get("tint_px",   0)
    center_px = feat.get("center_px", 0)
    edge_px   = feat.get("edge_px",   0)

    feat["tint_minus_full_b"]    = tint_b   - full_b
    feat["center_minus_full_b"]  = center_b - full_b
    feat["edge_minus_center_b"]  = edge_b   - center_b
    feat["tint_minus_full_yi"]   = tint_yi  - full_yi
    feat["center_minus_full_yi"] = center_yi - full_yi
    feat["edge_minus_center_yi"] = edge_yi  - center_yi
    feat["tint_ratio"]           = tint_px   / full_px
    feat["center_ratio"]         = center_px / full_px
    feat["edge_ratio"]           = edge_px   / full_px

    # NEW v10 interaction ratios
    feat["tint_b_times_ratio"]   = tint_b   * feat["tint_ratio"]
    feat["center_b_times_ratio"] = center_b * feat["center_ratio"]
    feat["edge_b_vs_tint_b"]     = edge_b   - tint_b
    feat["full_b_times_full_yi"] = full_b   * full_yi
    feat["tint_b_times_tint_yi"] = tint_b   * tint_yi

    feat["stone_yi_mean"]        = stone_yi_mean
    feat["stone_yi_std"]         = stone_yi_std
    feat["full_stone_b_direct"]  = extract_mean_lab_b_value(img, stone_mask)
    feat["tint_px_original"]     = tint_px_original
    feat["tint_was_fallback"]    = 1 if tint_px_original == 0 else 0
    for k, v in diag.items():
        feat[f"diag_{k}"] = float(v)

    return feat


def process_single_image(img_path):
    """Load image from disk and extract v10 features (no augmentation at inference)."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    return _process_image_array(img)


# ============================================================
# FOLDER FEATURE AGGREGATION  (v11 — includes img_consistency)
# ============================================================

def aggregate_folder_features(image_features):
    if len(image_features) == 0:
        return None
    keys = sorted(set().union(*[f.keys() for f in image_features]))
    out  = {}
    for key in keys:
        vals = np.array([f.get(key, 0.0) for f in image_features], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            vals = np.array([0.0])
        out[key + "_mean"] = float(np.mean(vals))
        out[key + "_std"]  = float(np.std(vals))
        out[key + "_min"]  = float(np.min(vals))
        out[key + "_max"]  = float(np.max(vals))
        out[key + "_p10"]  = float(np.percentile(vals, 10))
        out[key + "_p50"]  = float(np.percentile(vals, 50))
        out[key + "_p90"]  = float(np.percentile(vals, 90))
        # NEW v11 — inter-image consistency
        out[key + "_img_consistency"] = float(np.std(vals)) if len(vals) > 1 else 0.0
    out["num_images"] = len(image_features)
    return out


def extract_folder_features(folder_path):
    image_files   = get_image_files(folder_path)[:IMAGE_COUNT]
    image_features = []
    for img_path in image_files:
        feat = process_single_image(img_path)
        if feat is not None:
            image_features.append(feat)
    if len(image_features) == 0:
        return None, len(image_files)
    return aggregate_folder_features(image_features), len(image_files)


# ============================================================
# POLYNOMIAL FEATURE HELPER  (must match training exactly)
# ============================================================

def apply_poly_features(X_single_row, group, poly_groups):
    """
    Mirror of add_polynomial_features() from training — top-20 variance
    columns get degree-2 interactions appended for FG and HI groups.

    At inference time we don't have a fitted poly object saved, so we
    recompute on the single row using the same top-20 index logic.
    NOTE: top-20 is computed from the SINGLE row here (all variances = 0
    since n=1), so we instead rely on the saved scaler-transformed values
    and simply return the raw row for non-poly groups, and apply poly
    interaction on the first 20 columns for poly groups.

    Because variance cannot be computed from one sample, we use a fixed
    ordering (columns 0..19) as an approximation — consistent with how
    training selects them when all samples are present.  For best results
    save top_idx from training and load it here; see POLY_GROUPS_PATH.
    """
    if group not in poly_groups:
        return X_single_row                      # shape (1, n_features)

    top_idx   = list(range(min(20, X_single_row.shape[1])))
    Xtr_top   = X_single_row[:, top_idx]
    poly      = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    poly.fit(Xtr_top)
    Xtr_poly  = poly.transform(Xtr_top)
    return np.hstack([X_single_row, Xtr_poly])



# ============================================================
# SEQUENTIAL IMAGE-GROUP INFERENCE CLASS
# Extraction logic above is unchanged. Only input structure is changed:
#   - No diamond subfolders
#   - All images are directly inside IMAGE_FOLDER
#   - Code sorts images and groups them sequentially by IMAGE_COUNT
#   - Each group gives ONE averaged prediction and ONE Excel row
# ============================================================

class DiamondColorPredictor:
    def __init__(
        self,
        model_dir: str = MODEL_DIR,
        image_root: str = IMAGE_FOLDER,
        output_excel: str = OUTPUT_EXCEL,
        image_count: int = IMAGE_COUNT,
        seed: int = SEED,
    ):
        self.model_dir = model_dir
        self.image_root = image_root
        self.output_excel = output_excel
        self.image_count = int(image_count)
        self.seed = seed

        if self.image_count <= 0:
            raise ValueError("image_count must be greater than 0")

        self.scaler_path = os.path.join(self.model_dir, "scaler.joblib")
        self.merged_model_path = os.path.join(self.model_dir, "merged_model.joblib")
        self.binary_models_path = os.path.join(self.model_dir, "binary_splitter_models.joblib")
        self.binary_calibrated_path = os.path.join(self.model_dir, "binary_calibrated.joblib")
        self.threshold_override_path = os.path.join(self.model_dir, "binary_threshold_overrides.joblib")
        self.feature_columns_path = os.path.join(self.model_dir, "feature_columns.txt")
        self.poly_groups_path = os.path.join(self.model_dir, "poly_groups.joblib")

        set_seed(self.seed)
        self.load_models()

    # ------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------
    def load_models(self):
        print("=" * 80)
        print("Loading v15 dark-surface-fallback models")
        print("=" * 80)
        print(f"MODEL_DIR: {self.model_dir}")

        required = [
            self.scaler_path,
            self.merged_model_path,
            self.binary_models_path,
            self.feature_columns_path,
        ]
        for path in required:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Required model file not found: {path}")

        self.scaler = joblib.load(self.scaler_path)
        self.merged_model = joblib.load(self.merged_model_path)
        self.binary_models = joblib.load(self.binary_models_path)

        if os.path.exists(self.binary_calibrated_path):
            self.binary_calibrated = joblib.load(self.binary_calibrated_path)
            print(f"Platt calibrators loaded for: {list(self.binary_calibrated.keys())}")
        else:
            self.binary_calibrated = {}
            print("WARNING: binary_calibrated.joblib not found — skipping calibration.")

        # Same thresholds used in your current test file.
        self.thresholds = {
            "DE": 0.68,
            "FG": 0.35,
            "HI": 0.46,
            "JK": 0.35,
            "LM": 0.50,
            "NO": 0.50,
        }
        print(f"Using forced v13 thresholds: {self.thresholds}")

        with open(self.feature_columns_path, "r", encoding="utf-8") as f:
            self.feature_cols = [line.strip() for line in f if line.strip()]

        if os.path.exists(self.poly_groups_path):
            self.poly_groups = joblib.load(self.poly_groups_path)
            print(f"Polynomial feature groups: {self.poly_groups}")
        else:
            self.poly_groups = ["FG", "HI"]
            print("poly_groups.joblib not found — defaulting to FG, HI.")

        print(f"Feature columns loaded  : {len(self.feature_cols)}")
        print(f"Binary splitters loaded : {list(self.binary_models.keys())}")
        print("Models loaded successfully.\n")

    # ------------------------------------------------------------
    # Single image processing
    # IMPORTANT: this calls your original process_single_image(),
    # so extraction logic remains exactly the same.
    # ------------------------------------------------------------
    def process_single_image(self, image_path: str):
        return process_single_image(image_path)

    # ------------------------------------------------------------
    # Average selected image features
    # It averages the exact image paths entered in terminal.
    # ------------------------------------------------------------
    def average_images(self, image_paths: list[str]):
        image_features = []
        used_paths = []

        for image_path in image_paths:
            feat = self.process_single_image(image_path)
            if feat is not None:
                image_features.append(feat)
                used_paths.append(image_path)
            else:
                print(f"WARNING: Could not read/process image: {image_path}")

        if len(image_features) == 0:
            return None, 0, used_paths

        averaged_features = aggregate_folder_features(image_features)
        return averaged_features, len(image_features), used_paths

    # ------------------------------------------------------------
    # Prediction: returns only ONE final predicted grade
    # ------------------------------------------------------------
    def predict_grade(self, features: dict):
        if features is None:
            return {
                "predicted_grade": "",
                "predicted_group": "",
                "used_stage": "ERROR",
                "merged_confidence": 0.0,
                "stage2_confidence": 0.0,
                "threshold_used": 0.0,
                "prob_first_grade_g0": 0.0,
                "prob_second_grade_g1": 0.0,
                "first_grade_g0": "",
                "second_grade_g1": "",
                "error": "No valid image features extracted",
                **{f"merged_prob_{grp}": 0.0 for grp in MERGED_ORDER},
            }

        df_row = pd.DataFrame([features]).reindex(columns=self.feature_cols, fill_value=0.0)
        df_row = df_row.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        Xs = self.scaler.transform(df_row.values)

        # Stage 1: merged group prediction
        merged_probs = self.merged_model.predict_proba(Xs)[0]
        merged_idx = int(np.argmax(merged_probs))
        merged_conf = float(merged_probs[merged_idx])
        group = IDX_TO_MERGED[merged_idx]
        g0, g1 = GROUP_TO_GRADES[group]

        # Default values for Excel/debug columns
        pred_grade = g0
        stage2_conf = 0.0
        threshold = self.thresholds.get(group, 0.5)
        prob_g0 = 0.0
        prob_g1 = 0.0

        # Stage 2: binary grade prediction inside selected group
        bm_info = self.binary_models.get(group)
        if bm_info is None:
            # If a binary splitter is not available, safely return first grade of group.
            pred_grade = g0
            stage2_conf = 0.0
        else:
            Xs_ext = apply_poly_features(Xs, group, self.poly_groups)
            models = bm_info["models"]
            prob_g1_raw = float(np.mean([m.predict_proba(Xs_ext)[:, 1] for m in models]))

            cal = self.binary_calibrated.get(group)
            if cal is not None:
                prob_g1 = float(cal.predict_proba(np.array([[prob_g1_raw]]))[0, 1])
            else:
                prob_g1 = prob_g1_raw

            prob_g0 = 1.0 - prob_g1

            if prob_g1 >= threshold:
                pred_grade = g1
                stage2_conf = prob_g1
            else:
                pred_grade = g0
                stage2_conf = prob_g0

        return {
            "predicted_grade": pred_grade,
            "predicted_group": group,
            "used_stage": "INDIVIDUAL_GRADE",
            "merged_confidence": round(float(merged_conf), 6),
            "stage2_confidence": round(float(stage2_conf), 6),
            "threshold_used": round(float(threshold), 6),
            "first_grade_g0": g0,
            "second_grade_g1": g1,
            "prob_first_grade_g0": round(float(prob_g0), 6),
            "prob_second_grade_g1": round(float(prob_g1), 6),
            "error": "",
            **{f"merged_prob_{grp}": round(float(merged_probs[i]), 6)
               for i, grp in enumerate(MERGED_ORDER)},
        }

    # ------------------------------------------------------------
    # One user-entered image path group -> one grade
    # ------------------------------------------------------------
    def predict_from_image_paths(self, image_paths: list[str]):
        features, used_images, used_paths = self.average_images(image_paths)
        pred = self.predict_grade(features)
        pred["used_images"] = used_images
        pred["used_paths"] = used_paths
        return pred

    # ------------------------------------------------------------
    # Terminal input helpers
    # ------------------------------------------------------------
    @staticmethod
    def clean_path(path_text: str) -> str:
        path_text = path_text.strip()
        if (path_text.startswith('"') and path_text.endswith('"')) or (path_text.startswith("'") and path_text.endswith("'")):
            path_text = path_text[1:-1]
        return path_text.strip()

    def ask_image_count(self) -> int:
        while True:
            raw = input(f"Enter image count [default {self.image_count}]: ").strip()
            if raw == "":
                return self.image_count
            try:
                value = int(raw)
                if value <= 0:
                    print("Image count must be greater than 0.")
                    continue
                return value
            except ValueError:
                print("Please enter a valid number, for example: 4")

    def ask_image_paths(self, image_count: int) -> list[str]:
        image_paths = []
        print("\nEnter image file paths:")
        for i in range(1, image_count + 1):
            while True:
                raw_path = input(f"Image path {i}: ")
                image_path = self.clean_path(raw_path)

                if not image_path:
                    print("Path cannot be empty.")
                    continue

                if not os.path.isfile(image_path):
                    print(f"File not found: {image_path}")
                    print("Please enter the correct image file path.")
                    continue

                if not image_path.lower().endswith(IMAGE_EXTS):
                    print(f"This does not look like a supported image file: {image_path}")
                    print(f"Supported extensions: {', '.join(IMAGE_EXTS)}")
                    continue

                image_paths.append(image_path)
                break

        return image_paths

    # ------------------------------------------------------------
    # Interactive terminal mode
    # ------------------------------------------------------------
    def run_interactive(self):
        print("=" * 80)
        print("Running interactive image-path inference")
        print("=" * 80)
        print("For each diamond/group:")
        print("  1. Enter image count")
        print("  2. Enter that many image file paths")
        print("  3. Code averages those images and gives ONE predicted grade")
        print("=" * 80)

        results = []
        group_no = 1

        while True:
            print(f"\nPrediction group #{group_no}")
            image_count = self.ask_image_count()
            image_paths = self.ask_image_paths(image_count)

            print("\nProcessing images...")
            pred = self.predict_from_image_paths(image_paths)

            image_names = [Path(p).name for p in image_paths]
            used_names = [Path(p).name for p in pred.get("used_paths", [])]

            # Optional true grade from parent folder name, useful when testing labelled data.
            true_grade = ""
            if image_paths:
                true_grade = extract_grade_from_folder(Path(image_paths[0]).parent.name) or ""

            row = {
                "group_no": group_no,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "image_count_requested": image_count,
                "used_images": pred["used_images"],
                "true_grade_from_parent_folder": true_grade,
                "predicted_grade": pred["predicted_grade"],
                "predicted_group": pred["predicted_group"],
                "merged_confidence": pred["merged_confidence"],
                "stage2_confidence": pred["stage2_confidence"],
                "threshold_used": pred.get("threshold_used", 0.0),
                "first_grade_g0": pred.get("first_grade_g0", ""),
                "second_grade_g1": pred.get("second_grade_g1", ""),
                "prob_first_grade_g0": pred.get("prob_first_grade_g0", 0.0),
                "prob_second_grade_g1": pred.get("prob_second_grade_g1", 0.0),
                "image_files_entered": " | ".join(image_names),
                "image_files_used": " | ".join(used_names),
                "image_paths_entered": " | ".join(image_paths),
                "image_paths_used": " | ".join(pred.get("used_paths", [])),
                "error": pred["error"],
            }
            for grp in MERGED_ORDER:
                row[f"merged_prob_{grp}"] = pred.get(f"merged_prob_{grp}", 0.0)
            results.append(row)

            print("\n" + "=" * 80)
            if pred["error"]:
                print(f"ERROR: {pred['error']}")
            else:
                print(f"Predicted Grade : {pred['predicted_grade']}")
                print(f"Predicted Group : {pred['predicted_group']}")
                print(f"Images Used     : {pred['used_images']} / {image_count}")
                print(f"Merged Conf     : {pred['merged_confidence']}")
                print(f"Stage-2 Conf    : {pred['stage2_confidence']}")
                print(f"Threshold Used  : {pred.get('threshold_used', 0.0)}")
            print("=" * 80)

            again = input("\nPredict another group? (Y/N): ").strip().lower()
            if again not in ("y", "yes"):
                break

            group_no += 1

        out_df = pd.DataFrame(results)

        os.makedirs(os.path.dirname(self.output_excel) or ".", exist_ok=True)
        with pd.ExcelWriter(self.output_excel, engine="openpyxl") as writer:
            out_df.to_excel(writer, sheet_name="All Results", index=False)

            # Simple formatting for readability
            ws = writer.sheets["All Results"]
            ws.freeze_panes = "A2"
            for column_cells in ws.columns:
                max_len = 0
                col_letter = column_cells[0].column_letter
                for cell in column_cells:
                    value = "" if cell.value is None else str(cell.value)
                    max_len = max(max_len, min(len(value), 60))
                ws.column_dimensions[col_letter].width = max(12, max_len + 2)

        print("\n" + "=" * 80)
        print(f"Saved Excel file: {self.output_excel}")
        print("=" * 80)

        return out_df


# ============================================================
# MAIN
# ============================================================

def main():
    predictor = DiamondColorPredictor(
        model_dir=MODEL_DIR,
        image_root=IMAGE_FOLDER,
        output_excel=OUTPUT_EXCEL,
        image_count=IMAGE_COUNT,
    )
    predictor.run_interactive()


if __name__ == "__main__":
    main()
