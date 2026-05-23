from typing import Any, Dict, List


def build_summary_insights(context, profile: str = "business") -> List[Dict[str, Any]]:
    """
    Build concise rule-based findings for the report summary.
    """
    insights: List[Dict[str, Any]] = []
    quality = context.get_artifact("data_quality", {}) or {}
    row_count = quality.get("row_count", 0) or 0
    text_empty_count = quality.get("text_empty_count")

    if row_count and row_count < 10:
        insights.append({
            "level": "warning",
            "topic": "sample_size",
            "message": _message(
                profile,
                business=f"分析対象が{row_count}件と少ないため、モデル評価や傾向の解釈は参考値として扱ってください。",
                technical=f"Sample size is small: {row_count} rows.",
            ),
        })

    if row_count and isinstance(text_empty_count, int):
        empty_ratio = text_empty_count / row_count
        if empty_ratio >= 0.2:
            insights.append({
                "level": "warning",
                "topic": "text_quality",
                "message": _message(
                    profile,
                    business=f"自由記述の空欄率が{empty_ratio:.1%}です。テキスト分析の結果は回答済みデータに偏る可能性があります。",
                    technical=f"Empty text ratio is {empty_ratio:.1%}.",
                ),
            })

    feature_status = context.get_artifact("feature_extraction_status", {}) or {}
    if feature_status.get("status") == "skipped":
        insights.append({
            "level": "warning",
            "topic": "feature_extraction",
            "message": _message(
                profile,
                business=f"テキスト特徴量抽出は実行されませんでした。理由: {feature_status.get('reason', 'unknown reason')}",
                technical=f"Feature extraction skipped: {feature_status.get('reason', 'unknown reason')}",
            ),
        })

    pca_summary = context.get_artifact("pca_summary", {}) or {}
    if pca_summary.get("status") != "skipped" and pca_summary.get("cumulative_explained_variance") is not None:
        insights.append({
            "level": "info",
            "topic": "pca",
            "message": _message(
                profile,
                business=(
                    "PCAの累積寄与率は"
                    f"{pca_summary['cumulative_explained_variance']:.1%}です。散布図や代表コメントと併せて解釈してください。"
                ),
                technical=f"PCA cumulative explained variance is {pca_summary['cumulative_explained_variance']:.1%}.",
            ),
        })

    top_terms = context.get_artifact("top_tfidf_terms", []) or []
    if top_terms:
        terms = [item.get("term") for item in top_terms[:5] if item.get("term")]
        if terms:
            insights.append({
                "level": "info",
                "topic": "top_terms",
                "message": _message(
                    profile,
                    business=f"自由記述では「{', '.join(terms)}」などの語が目立ちます。頻出語だけでなく代表コメントも確認してください。",
                    technical=f"Top TF-IDF terms: {', '.join(terms)}.",
                ),
            })

    quant1 = _first_artifact(context, "quant1_", "_metrics")
    if quant1:
        training = quant1.get("training_metrics", {})
        test = quant1.get("test_metrics", {})
        if test.get("status") == "completed" and "r_squared" in training and "r_squared" in test:
            gap = training["r_squared"] - test["r_squared"]
            if gap > 0.3:
                insights.append({
                    "level": "warning",
                    "topic": "generalization_gap",
                    "message": _message(
                        profile,
                        business=f"回帰モデルは学習データとテストデータのR-squared差が{gap:.2f}あり、過学習の可能性があります。",
                        technical=f"Regression R-squared generalization gap is {gap:.2f}.",
                    ),
                })

    quant2 = _first_artifact(context, "quant2_", "_metrics")
    if quant2:
        class_distribution = quant2.get("class_distribution", {})
        if class_distribution:
            counts = list(class_distribution.values())
            total = sum(counts)
            if total:
                min_ratio = min(counts) / total
                if min_ratio < 0.2:
                    insights.append({
                        "level": "warning",
                        "topic": "class_balance",
                        "message": _message(
                            profile,
                            business=f"分類ターゲットの少数クラス比率が{min_ratio:.1%}です。分類評価は多数クラスに寄る可能性があります。",
                            technical=f"Minority class ratio is {min_ratio:.1%}.",
                        ),
                    })

    for key, metrics in context.artifacts.items():
        if not key.endswith("_metrics") or not isinstance(metrics, dict):
            continue
        if metrics.get("status") == "skipped":
            insights.append({
                "level": "warning",
                "topic": key,
                "message": _message(
                    profile,
                    business=f"{key} は実行されませんでした。理由: {metrics.get('reason', 'unknown reason')}",
                    technical=f"{key} skipped: {metrics.get('reason', 'unknown reason')}",
                ),
            })
            continue
        test_metrics = metrics.get("test_metrics", {})
        if isinstance(test_metrics, dict) and test_metrics.get("status") == "skipped":
            insights.append({
                "level": "warning",
                "topic": key,
                "message": _message(
                    profile,
                    business=f"{key} のテストデータ評価は実行されませんでした。理由: {test_metrics.get('reason', 'unknown reason')}",
                    technical=f"{key} test evaluation skipped: {test_metrics.get('reason', 'unknown reason')}",
                ),
            })
        cv_metrics = metrics.get("cv_metrics", {})
        if isinstance(cv_metrics, dict) and cv_metrics.get("status") == "skipped":
            insights.append({
                "level": "warning",
                "topic": key,
                "message": _message(
                    profile,
                    business=f"{key} の交差検証は実行されませんでした。理由: {cv_metrics.get('reason', 'unknown reason')}",
                    technical=f"{key} cross-validation skipped: {cv_metrics.get('reason', 'unknown reason')}",
                ),
            })

    if not insights:
        insights.append({
            "level": "info",
            "topic": "summary",
            "message": _message(
                profile,
                business="データ品質とモデル評価に重大な注意点は検出されませんでした。",
                technical="No major data quality or evaluation warnings were detected.",
            ),
        })

    return insights


def _message(profile: str, business: str, technical: str) -> str:
    return technical if profile == "technical" else business


def _first_artifact(context, prefix: str, suffix: str):
    for key, value in context.artifacts.items():
        if key.startswith(prefix) and key.endswith(suffix) and isinstance(value, dict):
            return value
    return None
