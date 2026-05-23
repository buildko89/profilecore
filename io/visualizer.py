import os
import warnings
from typing import Optional

import pandas as pd


class ReportVisualizer:
    """
    Generates optional figures for the Markdown report.
    """
    def __init__(
        self,
        context,
        output_dir: str = "output/figures",
        font_family: str = "",
        pca_color_col: str = "",
        figure_format: str = "png",
        figure_dpi: int = 150,
        figure_size=(7.0, 5.0),
        bar_figure_size=(8.0, 6.0),
        pca_cmap: str = "tab10",
        positive_color: str = "#4C78A8",
        negative_color: str = "#F58518",
    ):
        self.context = context
        self.output_dir = output_dir
        self.font_family = font_family
        self.pca_color_col = pca_color_col
        self.figure_format = figure_format.lower()
        self.figure_dpi = figure_dpi
        self.figure_size = figure_size
        self.bar_figure_size = bar_figure_size
        self.pca_cmap = pca_cmap
        self.positive_color = positive_color
        self.negative_color = negative_color

    def generate_all(self):
        try:
            import matplotlib.pyplot as plt
            from matplotlib import font_manager
        except Exception as exc:
            self.context.add_warning(f"Visualization skipped: matplotlib is not available ({exc}).")
            return

        self._configure_font(plt, font_manager)
        os.makedirs(self.output_dir, exist_ok=True)
        self._plot_pca_scatter(plt)
        self._plot_pca_explained_variance(plt)
        self._plot_missing_values(plt)
        self._plot_class_distribution(plt)
        self._plot_segment_pca_means(plt)
        self._plot_top_terms(plt)
        self._plot_quant1_scores(plt)
        self._plot_quant2_coefficients(plt)

    def _configure_font(self, plt, font_manager):
        available_fonts = {font.name for font in font_manager.fontManager.ttflist}
        candidates = []
        if self.font_family:
            candidates.append(self.font_family)
        candidates.extend([
            "Yu Gothic",
            "Meiryo",
            "MS Gothic",
            "Noto Sans CJK JP",
            "IPAexGothic",
            "TakaoGothic",
        ])

        selected = next((font for font in candidates if font in available_fonts), "")
        if selected:
            plt.rcParams["font.family"] = selected
            plt.rcParams["axes.unicode_minus"] = False
            self.context.set_artifact("visualization_font", {
                "status": "configured",
                "font_family": selected,
            })
        else:
            self.context.set_artifact("visualization_font", {
                "status": "fallback",
                "requested_font_family": self.font_family,
                "message": "No preferred Japanese font was found by matplotlib.",
            })

    def _plot_pca_scatter(self, plt):
        df = self._feature_dataframe()
        if df is None or not {"pca_1", "pca_2"}.issubset(df.columns):
            return

        fig, ax = plt.subplots(figsize=self.figure_size)
        if self.pca_color_col and self.pca_color_col in df.columns:
            categories = df[self.pca_color_col].astype(str)
            category_codes = categories.astype("category").cat.codes
            scatter = ax.scatter(df["pca_1"], df["pca_2"], c=category_codes, cmap=self.pca_cmap, alpha=0.75)
            handles = []
            category_values = list(categories.astype("category").cat.categories)
            for code, category in enumerate(category_values):
                handles.append(
                    plt.Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=scatter.cmap(scatter.norm(code)),
                        label=category,
                        markersize=8,
                    )
                )
            ax.legend(handles=handles, title=self.pca_color_col, loc="best")
            self.context.set_artifact("pca_visualization", {
                "color_column": self.pca_color_col,
                "color_categories": category_values,
            })
        else:
            ax.scatter(df["pca_1"], df["pca_2"], alpha=0.75)
            if self.pca_color_col:
                self.context.add_warning(
                    f"PCA color column '{self.pca_color_col}' was not found; scatter plot was generated without colors."
                )
        ax.set_title("PCA Scatter")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        self._save(fig, self._filename("pca_scatter"))

    def _plot_top_terms(self, plt):
        terms = self.context.get_artifact("top_tfidf_terms", [])
        if not terms:
            return
        df = pd.DataFrame(terms).head(15).sort_values("score")
        fig, ax = plt.subplots(figsize=self.figure_size)
        ax.barh(df["term"], df["score"], color=self.positive_color)
        ax.set_title("Top TF-IDF Terms")
        ax.set_xlabel("Mean TF-IDF")
        self._save(fig, self._filename("top_tfidf_terms"))

    def _plot_pca_explained_variance(self, plt):
        summary = self.context.get_artifact("pca_summary", {})
        ratios = summary.get("explained_variance_ratio") if isinstance(summary, dict) else None
        if not ratios:
            return
        labels = [f"PC{i + 1}" for i in range(len(ratios))]
        fig, ax = plt.subplots(figsize=self.figure_size)
        ax.bar(labels, ratios, color=self.positive_color)
        ax.set_title("PCA Explained Variance")
        ax.set_ylabel("Explained variance ratio")
        self._save(fig, self._filename("pca_explained_variance"))

    def _plot_missing_values(self, plt):
        quality = self.context.get_artifact("data_quality", {})
        missing = quality.get("missing_by_column") if isinstance(quality, dict) else None
        if not missing:
            return
        df = pd.DataFrame([
            {"column": column, "missing": count}
            for column, count in missing.items()
            if count > 0
        ])
        if df.empty:
            return
        df = df.sort_values("missing")
        fig, ax = plt.subplots(figsize=self.bar_figure_size)
        ax.barh(df["column"], df["missing"], color=self.negative_color)
        ax.set_title("Missing Values")
        ax.set_xlabel("Missing count")
        self._save(fig, self._filename("missing_values"))

    def _plot_class_distribution(self, plt):
        quality = self.context.get_artifact("data_quality", {})
        distributions = quality.get("class_distribution") if isinstance(quality, dict) else None
        if not distributions:
            return
        for target, distribution in distributions.items():
            df = pd.DataFrame([
                {"class": str(label), "count": count}
                for label, count in distribution.items()
            ])
            if df.empty:
                continue
            fig, ax = plt.subplots(figsize=self.figure_size)
            ax.bar(df["class"], df["count"], color=self.positive_color)
            ax.set_title(f"Class Distribution: {target}")
            ax.set_xlabel("Class")
            ax.set_ylabel("Count")
            self._save(fig, self._filename(f"class_distribution_{target}"))

    def _plot_segment_pca_means(self, plt):
        segment_means = self.context.get_artifact("pca_segment_means", {})
        if not segment_means:
            return
        for segment_col, rows in segment_means.items():
            df = pd.DataFrame(rows)
            if df.empty or "pca_1_mean" not in df.columns:
                continue
            df = df.sort_values("pca_1_mean")
            fig, ax = plt.subplots(figsize=self.bar_figure_size)
            colors = [
                self.positive_color if value >= 0 else self.negative_color
                for value in df["pca_1_mean"]
            ]
            ax.barh(df["category"], df["pca_1_mean"], color=colors)
            ax.set_title(f"Segment PCA Mean: {segment_col}")
            ax.set_xlabel("PC1 mean")
            self._save(fig, self._filename(f"segment_pca_mean_{segment_col}"))

    def _plot_quant1_scores(self, plt):
        for key, df in self.context.data.items():
            if not key.startswith("quant1_") or not isinstance(df, pd.DataFrame):
                continue
            if not {"Item", "Category", "Score"}.issubset(df.columns):
                continue
            plot_df = df[df["Item"] != "SYSTEM"].copy().head(30)
            if plot_df.empty:
                continue
            plot_df["Label"] = plot_df["Item"].astype(str) + ":" + plot_df["Category"].astype(str)
            plot_df = plot_df.sort_values("Score")
            fig, ax = plt.subplots(figsize=self.bar_figure_size)
            colors = [
                self.positive_color if value >= 0 else self.negative_color
                for value in plot_df["Score"]
            ]
            ax.barh(plot_df["Label"], plot_df["Score"], color=colors)
            ax.set_title(key)
            ax.set_xlabel("Score")
            self._save(fig, self._filename(f"{key}_scores"))

    def _plot_quant2_coefficients(self, plt):
        for key, df in self.context.data.items():
            if not key.startswith("quant2_") or not isinstance(df, pd.DataFrame) or df.empty:
                continue
            series = df.iloc[:, 0].sort_values()
            if len(series) > 30:
                series = pd.concat([series.head(15), series.tail(15)])
            fig, ax = plt.subplots(figsize=self.bar_figure_size)
            colors = [
                self.positive_color if value >= 0 else self.negative_color
                for value in series.values
            ]
            ax.barh(series.index.astype(str), series.values, color=colors)
            ax.set_title(key)
            ax.set_xlabel("Coefficient")
            self._save(fig, self._filename(f"{key}_coefficients"))

    def _feature_dataframe(self) -> Optional[pd.DataFrame]:
        for key, df in self.context.data.items():
            if key.endswith("_features") and isinstance(df, pd.DataFrame):
                return df
        return None

    def _save(self, fig, filename: str):
        path = os.path.join(self.output_dir, filename)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            fig.tight_layout()
            fig.savefig(path, dpi=self.figure_dpi)
        if caught:
            glyph_warnings = [
                warning for warning in caught
                if "Glyph" in str(warning.message)
            ]
            if glyph_warnings:
                self.context.add_warning(
                    f"Visualization '{filename}' may have missing Japanese glyphs in the current matplotlib font."
                )
        fig.clear()
        self.context.add_output("figure", path)

    def _filename(self, stem: str) -> str:
        return f"{stem}.{self.figure_format}"
