import os
import pandas as pd
from datetime import datetime

class ReportExporter:
    """
    Automates analysis report generation in Markdown.
    """
    def __init__(self, context, output_dir: str = "output"):
        self.context = context
        self.output_dir = output_dir

    def export_markdown(self, filename: str = "report.md"):
        output_dir = self.output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# ProfileCore Analysis Report\n")
            f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            self._write_executive_summary(f)
            self._write_data_quality(f)
            self._write_text_mining(f)
            self._write_outputs(f)
            self._write_quantification(f, "quant1", "Quantification Type I")
            self._write_quantification(f, "quant2", "Quantification Type II")
            self._write_warnings(f)
            self._write_appendix(f)
        
        self.context.add_output("report", output_path)
        print(f"Report exported to: {output_path}")

    def _write_executive_summary(self, f):
        quality = self.context.get_artifact("data_quality", {})
        feature_status = self.context.get_artifact("feature_extraction_status", {})
        f.write("## 1. Executive Summary\n\n")
        f.write(f"- Rows analyzed: {quality.get('row_count', 'N/A')}\n")
        f.write(f"- Columns analyzed: {quality.get('column_count', 'N/A')}\n")
        if "text_empty_count" in quality:
            f.write(f"- Empty text rows: {quality.get('text_empty_count')}\n")
        f.write(f"- Feature extraction: {feature_status.get('status', 'not_run')}\n")
        if feature_status.get("reason"):
            f.write(f"- Feature extraction note: {feature_status['reason']}\n")

        metric_keys = [key for key in self.context.artifacts if key.endswith("_metrics")]
        for key in metric_keys:
            metrics = self.context.artifacts[key]
            status = metrics.get("status", "unknown")
            f.write(f"- {key}: {status}")
            if status == "completed":
                if "r_squared" in metrics:
                    f.write(f" (R-squared={metrics['r_squared']:.4f})")
                if "accuracy" in metrics:
                    f.write(f" (accuracy={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f})")
            elif metrics.get("reason"):
                f.write(f" ({metrics['reason']})")
            f.write("\n")
        f.write("\n")
        self._write_summary_insights(f)

    def _write_summary_insights(self, f):
        insights = self.context.get_artifact("summary_insights", [])
        if not insights:
            return
        f.write("### Key Findings\n\n")
        for insight in insights:
            if isinstance(insight, dict):
                level = insight.get("level", "info")
                message = insight.get("message", "")
                f.write(f"- **{level}**: {message}\n")
            else:
                f.write(f"- {insight}\n")
        f.write("\n")

    def _write_data_quality(self, f):
        quality = self.context.get_artifact("data_quality")
        f.write("## 2. Data Quality\n\n")
        if not quality:
            f.write("No data quality summary was generated.\n\n")
            return

        summary_rows = [
            {"Metric": "Rows", "Value": quality.get("row_count")},
            {"Metric": "Columns", "Value": quality.get("column_count")},
            {"Metric": "Text column", "Value": quality.get("text_column", "")},
            {"Metric": "Empty text rows", "Value": quality.get("text_empty_count", "")},
        ]
        f.write(pd.DataFrame(summary_rows).to_markdown(index=False))
        f.write("\n\n")
        self._write_dict_table(f, "Missing by Column", quality.get("missing_by_column", {}), "Column", "Missing")
        self._write_dict_table(f, "Unique by Category Column", quality.get("unique_by_column", {}), "Column", "Unique")
        target_missing = quality.get("target_missing", {})
        if target_missing:
            self._write_dict_table(f, "Target Missing", target_missing, "Target", "Missing")
        for target, distribution in quality.get("class_distribution", {}).items():
            self._write_dict_table(f, f"Class Distribution: {target}", distribution, "Class", "Count")

    def _write_text_mining(self, f):
        f.write("## 3. Text Mining and PCA Interpretation\n\n")
        self._write_artifact_dict(f, "Tokenizer Status", self.context.get_artifact("tokenizer_status"))
        self._write_artifact_dict(f, "Text Analysis Summary", self.context.get_artifact("text_analysis_summary"))
        self._write_artifact_dict(f, "TF-IDF Summary", self.context.get_artifact("tfidf_summary"))
        self._write_records(f, "Top TF-IDF Terms", self.context.get_artifact("top_tfidf_terms"))
        self._write_artifact_dict(f, "PCA Summary", self.context.get_artifact("pca_summary"))

        loadings = self.context.get_artifact("pca_loadings")
        if loadings:
            f.write("### PCA Loadings\n\n")
            for pc_name, directions in loadings.items():
                f.write(f"#### {pc_name}\n\n")
                for direction, rows in directions.items():
                    self._write_records(f, direction.title(), rows)

        representatives = self.context.get_artifact("pca_representative_comments")
        if representatives:
            f.write("### Representative Comments\n\n")
            for key, rows in representatives.items():
                self._write_records(f, key, rows)

        segment_means = self.context.get_artifact("pca_segment_means")
        if segment_means:
            f.write("### Segment PCA Means\n\n")
            for key, rows in segment_means.items():
                self._write_records(f, key, rows)

    def _write_quantification(self, f, prefix: str, title: str):
        f.write(f"## {title}\n\n")
        matching_data = {
            key: value for key, value in self.context.data.items()
            if key.startswith(f"{prefix}_")
        }
        matching_metrics = {
            key: value for key, value in self.context.artifacts.items()
            if key.startswith(f"{prefix}_") and key.endswith("_metrics")
        }
        matching_diagnostics = {
            key: value for key, value in self.context.artifacts.items()
            if key.startswith(f"{prefix}_") and key.endswith("_diagnostics")
        }
        if not matching_data and not matching_metrics and not matching_diagnostics:
            f.write("No results were generated.\n\n")
            return

        for key, metrics in matching_metrics.items():
            self._write_model_metrics(f, key, metrics)

        for key, diagnostics in matching_diagnostics.items():
            self._write_diagnostics(f, key, diagnostics)

        for key, data in matching_data.items():
            f.write(f"### {key}\n\n")
            if isinstance(data, pd.DataFrame):
                f.write(data.head(30).to_markdown())
            else:
                f.write(str(data))
            f.write("\n\n")

    def _write_outputs(self, f):
        figures = self.context.outputs.get("figure", [])
        if not figures:
            return
        f.write("## Figures\n\n")
        for path in figures:
            normalized = os.path.relpath(path, self.output_dir).replace("\\", "/")
            f.write(f"![{os.path.basename(path)}]({normalized})\n\n")

    def _write_model_metrics(self, f, title: str, metrics):
        if not metrics:
            return
        f.write(f"### {title}\n\n")
        if not isinstance(metrics, dict):
            f.write(str(metrics))
            f.write("\n\n")
            return

        status = metrics.get("status", "unknown")
        overview_keys = [
            "status",
            "target",
            "valid_rows",
            "dropped_rows",
            "feature_count",
            "evaluation_note",
            "reason",
        ]
        overview_rows = [
            {"Metric": key, "Value": metrics[key]}
            for key in overview_keys
            if key in metrics
        ]
        if overview_rows:
            f.write("#### Overview\n\n")
            f.write(pd.DataFrame(overview_rows).to_markdown(index=False))
            f.write("\n\n")

        if status != "completed":
            return

        self._write_metric_block(
            f,
            "Training Metrics",
            metrics.get("training_metrics", self._legacy_training_metrics(metrics)),
        )
        self._write_metric_block(f, "Test Metrics", metrics.get("test_metrics"))
        self._write_metric_block(f, "Cross-Validation Metrics", metrics.get("cv_metrics"))

        if "class_distribution" in metrics:
            self._write_dict_table(
                f,
                "Class Distribution",
                metrics["class_distribution"],
                "Class",
                "Count",
            )

    def _write_metric_block(self, f, title: str, metrics):
        if not metrics:
            return
        f.write(f"#### {title}\n\n")
        if not isinstance(metrics, dict):
            f.write(str(metrics))
            f.write("\n\n")
            return

        matrix = metrics.get("confusion_matrix")
        matrix_labels = metrics.get("confusion_matrix_labels", [])
        rows = []
        for key, value in metrics.items():
            if key in {"confusion_matrix", "confusion_matrix_labels"}:
                continue
            rows.append({"Metric": key, "Value": self._format_metric_value(value)})

        if rows:
            f.write(pd.DataFrame(rows).to_markdown(index=False))
            f.write("\n\n")

        if matrix:
            self._write_confusion_matrix(f, matrix, matrix_labels)

    def _write_diagnostics(self, f, title: str, diagnostics):
        if not diagnostics:
            return
        f.write(f"### {title}\n\n")
        spec = diagnostics.get("spec") if isinstance(diagnostics, dict) else None
        if spec:
            self._write_artifact_dict(f, "Quantification Specification", spec)
        items = diagnostics.get("items") if isinstance(diagnostics, dict) else None
        if items:
            self._write_records(f, "Item Diagnostics", items)
        remaining = {
            key: value for key, value in diagnostics.items()
            if key not in {"spec", "items"}
        } if isinstance(diagnostics, dict) else {}
        if remaining:
            self._write_artifact_dict(f, "Diagnostics Summary", remaining)

    def _write_confusion_matrix(self, f, matrix, labels):
        f.write("##### Confusion Matrix\n\n")
        if not labels:
            labels = [str(index) for index in range(len(matrix))]
        rows = []
        for actual_label, values in zip(labels, matrix):
            row = {"Actual": actual_label}
            for predicted_label, value in zip(labels, values):
                row[f"Predicted {predicted_label}"] = value
            rows.append(row)
        f.write(pd.DataFrame(rows).to_markdown(index=False))
        f.write("\n\n")

    def _legacy_training_metrics(self, metrics):
        keys = ["r_squared", "mae", "rmse", "accuracy", "precision", "recall", "f1"]
        return {key: metrics[key] for key in keys if key in metrics}

    def _format_metric_value(self, value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return value

    def _write_warnings(self, f):
        f.write("## Warnings\n\n")
        warnings = self.context.get_warnings()
        if not warnings:
            f.write("No warnings.\n\n")
            return
        for warning in warnings:
            f.write(f"- {warning}\n")
        f.write("\n")

    def _write_appendix(self, f):
        f.write("## Appendix\n\n")
        f.write("### Analysis Logs\n\n")
        for log in self.context.get_logs():
            f.write(f"- {log}\n")
        f.write("\n")

        if self.context.settings:
            self._write_artifact_dict(f, "Settings", self.context.settings)

        f.write("### Data Samples\n\n")
        for key, data in self.context.data.items():
            f.write(f"#### {key}\n\n")
            if isinstance(data, pd.DataFrame):
                f.write(data.head(10).to_markdown())
            else:
                f.write(str(data))
            f.write("\n\n")

    def _write_dict_table(self, f, title: str, values: dict, key_name: str, value_name: str):
        if not values:
            return
        f.write(f"### {title}\n\n")
        rows = [{key_name: key, value_name: value} for key, value in values.items()]
        f.write(pd.DataFrame(rows).to_markdown(index=False))
        f.write("\n\n")

    def _write_artifact_dict(self, f, title: str, value):
        if not value:
            return
        f.write(f"### {title}\n\n")
        if isinstance(value, dict):
            rows = []
            for key, item in value.items():
                if isinstance(item, (dict, list)):
                    rows.append({"Key": key, "Value": str(item)})
                else:
                    rows.append({"Key": key, "Value": item})
            f.write(pd.DataFrame(rows).to_markdown(index=False))
        else:
            f.write(str(value))
        f.write("\n\n")

    def _write_records(self, f, title: str, rows):
        if not rows:
            return
        f.write(f"### {title}\n\n")
        f.write(pd.DataFrame(rows).to_markdown(index=False))
        f.write("\n\n")
