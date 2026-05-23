from typing import Any, Dict, Iterable, Optional

import pandas as pd


def build_data_quality_summary(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    q1_target: Optional[str] = None,
    q1_features: Optional[Iterable[str]] = None,
    q2_target: Optional[str] = None,
    q2_features: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Build a small, JSON-friendly data quality summary for the report.
    """
    q1_features = list(q1_features or [])
    q2_features = list(q2_features or [])
    category_cols = list(dict.fromkeys(q1_features + q2_features))
    target_cols = [col for col in [q1_target, q2_target] if col]

    summary: Dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_by_column": {
            str(col): int(count) for col, count in df.isna().sum().items()
        },
        "unique_by_column": {},
        "target_missing": {},
        "class_distribution": {},
    }

    if text_col:
        if text_col in df.columns:
            text_series = df[text_col]
            empty_count = text_series.apply(
                lambda value: pd.isna(value) or str(value).strip() == ""
            ).sum()
            summary["text_column"] = text_col
            summary["text_empty_count"] = int(empty_count)
        else:
            summary["text_column"] = text_col
            summary["text_empty_count"] = None
            summary["text_column_missing"] = True

    for col in category_cols:
        if col in df.columns:
            summary["unique_by_column"][col] = int(df[col].nunique(dropna=True))

    for col in target_cols:
        if col in df.columns:
            summary["target_missing"][col] = int(df[col].isna().sum())

    if q2_target and q2_target in df.columns:
        summary["class_distribution"][q2_target] = {
            str(label): int(count)
            for label, count in df[q2_target].value_counts(dropna=False).items()
        }

    return summary
