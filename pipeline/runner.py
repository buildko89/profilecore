import pandas as pd
from profilecore.core.config import ProfileCoreConfig
from profilecore.core.context import ProfileCoreContext
from profilecore.core.insights import build_summary_insights
from profilecore.core.quality import build_data_quality_summary
from profilecore.text.analyzer import TextAnalyzer
from profilecore.text.feature_extractor import TextFeatureExtractor
from profilecore.stats.quantification import QuantificationModule
from profilecore.io.exporter import ReportExporter
from profilecore.io.visualizer import ReportVisualizer

class ProfileCorePipeline:
    def __init__(self, config=None):
        self.context = ProfileCoreContext()
        self.config = config or ProfileCoreConfig()
        config_errors = self.config.validate()
        if config_errors:
            raise ValueError("Invalid ProfileCoreConfig: " + "; ".join(config_errors))
        self.context.set_setting("config", self.config.to_dict())

    def run_survey_analysis(self, df: pd.DataFrame, text_col: str, 
                            q1_target: str, q1_features: list,
                            q2_target: str, q2_features: list):
        # 1. Load Data
        self.context.set_data("raw_data", df)
        self.context.set_artifact(
            "data_quality",
            build_data_quality_summary(
                df,
                text_col=text_col,
                q1_target=q1_target,
                q1_features=q1_features,
                q2_target=q2_target,
                q2_features=q2_features,
            )
        )

        # 2. Text Analysis (Clean + Sudachi)
        text_mod = TextAnalyzer(
            self.context,
            split_mode=self.config.text.sudachi_split_mode,
            allowed_pos=self.config.text.allowed_pos,
            stopwords=self.config.text.stopwords,
            normalization_map=self.config.text.normalization_map,
        )
        text_mod.run("raw_data", text_col)

        # 3. Feature Extraction (TF-IDF + PCA)
        feature_mod = TextFeatureExtractor(
            self.context,
            n_components=self.config.feature.pca_components,
            min_df=self.config.feature.tfidf_min_df,
            max_df=self.config.feature.tfidf_max_df,
            ngram_range=self.config.feature.ngram_range,
        )
        feature_mod.run(
            "raw_data_analyzed",
            token_col='tokens',
            text_col=text_col,
            segment_cols=q1_features
        )

        # 4. Stats: Quantification Type I
        # Use the data after feature extraction
        stat_mod = QuantificationModule(self.context)
        stat_mod.high_cardinality_threshold = self.config.model.high_cardinality_threshold
        stat_mod.enable_train_test_split = self.config.model.enable_train_test_split
        stat_mod.test_size = self.config.model.test_size
        stat_mod.random_state = self.config.model.random_state
        stat_mod.enable_cross_validation = self.config.model.enable_cross_validation
        stat_mod.cv_folds = self.config.model.cv_folds
        stat_mod.run_type_1("raw_data_analyzed_features", q1_target, q1_features)

        # 5. Stats: Quantification Type II
        stat_mod.run_type_2("raw_data_analyzed_features", q2_target, q2_features)

        self.context.set_artifact(
            "summary_insights",
            build_summary_insights(self.context, profile=self.config.report.insight_profile)
        )

        if self.config.report.enable_visualizations:
            import os
            visualizer = ReportVisualizer(
                self.context,
                output_dir=os.path.join(self.config.report.output_dir, "figures"),
                font_family=self.config.report.matplotlib_font_family,
                pca_color_col=self.config.report.pca_color_col,
                figure_format=self.config.report.figure_format,
                figure_dpi=self.config.report.figure_dpi,
                figure_size=(self.config.report.figure_width, self.config.report.figure_height),
                bar_figure_size=(self.config.report.bar_figure_width, self.config.report.bar_figure_height),
                pca_cmap=self.config.report.pca_cmap,
                positive_color=self.config.report.positive_color,
                negative_color=self.config.report.negative_color,
            )
            visualizer.generate_all()

        # 6. Export Results
        exporter = ReportExporter(self.context, output_dir=self.config.report.output_dir)
        exporter.export_markdown(self.config.report.report_filename)

        return self.context

