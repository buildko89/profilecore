"""Statistical anomaly and outlier detection module.

Inspired by CISCO/Splunk Threat Hunting techniques and robust statistics.
Provides standard deviation, IQR, Z-Score, and Modified Z-Score (MAD).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np


def calculate_modified_z_score(
    data: Sequence[Union[int, float]],
    threshold: float = 3.5,
) -> List[Dict[str, Any]]:
    """Calculate Modified Z-Score using Median Absolute Deviation (MAD).

    Extremely robust against outliers. Recommended for cybersecurity telemetry.
    Formula: M_i = 0.6745 * (x_i - median) / MAD
    where MAD = 1.4826 * median(|x - median|) or standard MAD.

    Returns:
        List of dicts with keys: 'value', 'modified_z_score', 'is_outlier'.
    """
    if not data or len(data) == 0:
        return []

    clean_data = [float(v) for v in data if v is not None and not math.isnan(float(v))]
    if len(clean_data) < 3:
        return [
            {"value": v, "modified_z_score": 0.0, "is_outlier": False}
            for v in data
        ]

    arr = np.array(clean_data, dtype=float)
    median = float(np.median(arr))
    abs_diff = np.abs(arr - median)
    raw_mad = float(np.median(abs_diff))

    # Standard consistency constant for normal distribution
    mad = 1.4826 * raw_mad

    # Handle case where MAD is 0 (more than 50% identical values)
    if mad == 0.0:
        mean_abs_diff = float(np.mean(abs_diff))
        mad = 1.253314 * mean_abs_diff

    results = []
    for raw_val in data:
        if raw_val is None or math.isnan(float(raw_val)):
            results.append({"value": raw_val, "modified_z_score": 0.0, "is_outlier": False})
            continue

        val = float(raw_val)
        if mad > 0:
            score = 0.6745 * (val - median) / (raw_mad if raw_mad > 0 else mad)
        else:
            score = 0.0

        results.append({
            "value": raw_val,
            "modified_z_score": float(score),
            "is_outlier": bool(abs(score) > threshold),
        })

    return results


def calculate_z_score(
    data: Sequence[Union[int, float]],
    threshold: float = 3.0,
) -> List[Dict[str, Any]]:
    """Calculate standard Z-Score: (x - mean) / std.

    Returns:
        List of dicts with keys: 'value', 'z_score', 'is_outlier'.
    """
    if not data or len(data) == 0:
        return []

    clean_data = [float(v) for v in data if v is not None and not math.isnan(float(v))]
    if len(clean_data) < 2:
        return [{"value": v, "z_score": 0.0, "is_outlier": False} for v in data]

    arr = np.array(clean_data, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))

    results = []
    for raw_val in data:
        if raw_val is None or math.isnan(float(raw_val)):
            results.append({"value": raw_val, "z_score": 0.0, "is_outlier": False})
            continue

        val = float(raw_val)
        if std > 0:
            score = (val - mean) / std
        else:
            score = 0.0

        results.append({
            "value": raw_val,
            "z_score": float(score),
            "is_outlier": bool(abs(score) > threshold),
        })

    return results


def calculate_iqr_bounds(
    data: Sequence[Union[int, float]],
    multiplier: float = 1.5,
) -> Dict[str, Any]:
    """Calculate Interquartile Range (IQR) and outer bounds [Q1 - k*IQR, Q3 + k*IQR].

    Returns:
        Dict with keys: 'q1', 'median', 'q3', 'iqr', 'lower_bound', 'upper_bound'.
    """
    clean_data = [float(v) for v in data if v is not None and not math.isnan(float(v))]
    if not clean_data:
        return {
            "q1": 0.0,
            "median": 0.0,
            "q3": 0.0,
            "iqr": 0.0,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
        }

    arr = np.array(clean_data, dtype=float)
    q1 = float(np.percentile(arr, 25))
    median = float(np.median(arr))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    return {
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }


def calculate_variance_beacon(
    timestamps: Sequence[float],
) -> Dict[str, float]:
    """Calculate time intervals (gap) and variance for C2 beacon detection.

    Returns:
        Dict with keys: 'count', 'mean_gap', 'gap_variance', 'is_beacon_suspect'.
    """
    if len(timestamps) < 3:
        return {
            "count": len(timestamps),
            "mean_gap": 0.0,
            "gap_variance": 999999.0,
            "is_beacon_suspect": False,
        }

    sorted_ts = sorted([float(t) for t in timestamps])
    gaps = np.diff(sorted_ts)

    mean_gap = float(np.mean(gaps))
    variance = float(np.var(gaps))

    # Splunk Cookbook criteria: Variance < 60, count >= 3, mean_gap >= 1.0
    is_suspect = bool(variance < 60.0 and len(timestamps) >= 3 and mean_gap >= 1.0)

    return {
        "count": len(timestamps),
        "mean_gap": round(mean_gap, 3),
        "gap_variance": round(variance, 3),
        "is_beacon_suspect": is_suspect,
    }
