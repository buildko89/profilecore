
import unittest
import pandas as pd
import numpy as np
import os
import sys
import tempfile
import json

# Add parent directory to sys.path to allow importing 'profilecore'
sys.path.append(os.path.dirname(os.getcwd()))

from profilecore.pipeline.runner import ProfileCorePipeline
from profilecore.core.config import ProfileCoreConfig
from profilecore.cli import main as cli_main
from profilecore.text.cleaner import TextCleaner

class TestProfileCore(unittest.TestCase):
    def test_text_cleaner(self):
        cleaner = TextCleaner()
        self.assertEqual(cleaner.clean("こんにちは！ https://google.com"), "こんにちは")
        self.assertEqual(cleaner.clean("メール: test@example.com です。"), "メール です")
        
        cleaner_with_nums = TextCleaner(remove_numbers=True)
        self.assertEqual(cleaner_with_nums.clean("2026年です"), "年です")

    def test_pipeline_execution(self):
        # Create dummy data
        data = {
            'text': [
                "サービスがとても良いです。満足しています。",
                "価格が高いと感じます。改善してほしい。",
                "デザインが素晴らしい。また使いたい。",
                "使い勝手が悪いです。UIを見直すべき。",
                "サポートの対応が早くて助かりました。"
            ],
            'satisfaction': [5, 2, 5, 1, 4],
            'gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '20s', '40s', '30s'],
            'will_recommend': [1, 0, 1, 0, 1]
        }
        df = pd.DataFrame(data)
        
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)
        
        # Run analysis
        pipeline.run_survey_analysis(
            df, 
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )
        
        # Verify results exist in context
        self.assertIn("raw_data_analyzed", pipeline.context.data)
        self.assertIn("quant1_satisfaction", pipeline.context.data)
        self.assertIn("quant2_will_recommend", pipeline.context.data)
        
        # Check if report was generated
        self.assertTrue(os.path.exists("output/profilecore_analysis_report.md"))

    def test_empty_text_rows_do_not_crash(self):
        df = pd.DataFrame({
            'text': ["良いです", "", None, "改善してほしい"],
            'satisfaction': [5, 3, 2, 1],
            'gender': ['Male', 'Female', 'Female', 'Male'],
            'age_group': ['20s', '30s', '30s', '40s'],
            'will_recommend': [1, 0, 0, 1]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)

        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        self.assertIn("data_quality", context.artifacts)
        self.assertEqual(context.artifacts["data_quality"]["text_empty_count"], 2)
        self.assertIn("raw_data_analyzed_features", context.data)

    def test_all_empty_text_skips_pca(self):
        df = pd.DataFrame({
            'text': ["", None, "   "],
            'satisfaction': [5, 3, 1],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 0, 1]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)

        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        status = context.get_artifact("feature_extraction_status")
        self.assertEqual(status["status"], "skipped")
        self.assertIn("All tokenized documents are empty", status["reason"])
        self.assertIn("raw_data_analyzed_features", context.data)

    def test_single_class_classification_skips(self):
        df = pd.DataFrame({
            'text': ["良い", "普通", "悪い"],
            'satisfaction': [5, 3, 1],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 1, 1]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)

        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        metrics = context.get_artifact("quant2_will_recommend_metrics")
        self.assertEqual(metrics["status"], "skipped")
        self.assertIn("at least 2 classes", metrics["reason"])

    def test_pca_components_are_adjusted(self):
        df = pd.DataFrame({
            'text': ["価格 良い", "品質 良い", "サポート 早い"],
            'satisfaction': [5, 4, 3],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 0, 1]
        })
        config = ProfileCoreConfig()
        config.feature.pca_components = 10
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)

        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        pca_summary = context.get_artifact("pca_summary")
        self.assertLessEqual(pca_summary["actual_components"], 3)
        self.assertEqual(pca_summary["requested_components"], 10)

    def test_report_contains_new_sections(self):
        report_path = "output/profilecore_analysis_report.md"
        if os.path.exists(report_path):
            os.remove(report_path)

        df = pd.DataFrame({
            'text': ["サービスが良い", "価格が高い", "サポートが早い"],
            'satisfaction': [5, 2, 4],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 0, 1]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)

        pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        with open(report_path, "r", encoding="utf-8") as f:
            report = f.read()
        self.assertIn("## 1. Executive Summary", report)
        self.assertIn("## 2. Data Quality", report)
        self.assertIn("## 3. Text Mining and PCA Interpretation", report)
        self.assertIn("## Warnings", report)

    def test_config_from_json(self):
        config_json = """
{
  "text": {
    "sudachi_split_mode": "A",
    "allowed_pos": ["名詞"],
    "stopwords": ["する"],
    "normalization_map": {"UI": "ユーザーインターフェース"}
  },
  "feature": {
    "pca_components": 3,
    "ngram_range": [1, 2]
  },
  "report": {
    "enable_visualizations": false,
    "report_filename": "custom_report.md",
    "insight_profile": "technical",
    "pca_color_col": "will_recommend",
    "figure_format": "svg",
    "figure_dpi": 120,
    "figure_width": 6.5,
    "figure_height": 4.5,
    "bar_figure_width": 7.5,
    "bar_figure_height": 5.5,
    "pca_cmap": "viridis",
    "positive_color": "#111111",
    "negative_color": "#eeeeee"
  },
  "model": {
    "high_cardinality_threshold": 5,
    "enable_train_test_split": false,
    "test_size": 0.3,
    "random_state": 7,
    "enable_cross_validation": false,
    "cv_folds": 3
  }
}
"""
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as f:
            f.write(config_json)
            path = f.name
        try:
            config = ProfileCoreConfig.from_json(path)
        finally:
            os.remove(path)

        self.assertEqual(config.text.sudachi_split_mode, "A")
        self.assertEqual(config.text.allowed_pos, ["名詞"])
        self.assertEqual(config.text.stopwords, ["する"])
        self.assertEqual(config.text.normalization_map["UI"], "ユーザーインターフェース")
        self.assertEqual(config.feature.pca_components, 3)
        self.assertEqual(config.feature.ngram_range, (1, 2))
        self.assertFalse(config.report.enable_visualizations)
        self.assertEqual(config.report.pca_color_col, "will_recommend")
        self.assertEqual(config.report.insight_profile, "technical")
        self.assertEqual(config.report.figure_format, "svg")
        self.assertEqual(config.report.figure_dpi, 120)
        self.assertEqual(config.report.figure_width, 6.5)
        self.assertEqual(config.report.pca_cmap, "viridis")
        self.assertEqual(config.report.positive_color, "#111111")
        self.assertEqual(config.model.high_cardinality_threshold, 5)
        self.assertFalse(config.model.enable_train_test_split)
        self.assertEqual(config.model.test_size, 0.3)
        self.assertEqual(config.model.random_state, 7)
        self.assertFalse(config.model.enable_cross_validation)
        self.assertEqual(config.model.cv_folds, 3)

    def test_stopwords_and_normalization_map_are_applied(self):
        df = pd.DataFrame({
            'text': ["UIが良いです", "UIを改善してほしい", "価格が高い"],
            'satisfaction': [5, 3, 1],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 0, 0]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        config.text.stopwords = ["良い"]
        config.text.normalization_map = {"UI": "ユーザーインターフェース"}
        pipeline = ProfileCorePipeline(config=config)

        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        analyzed = context.get_data("raw_data_analyzed")
        summary = context.get_artifact("text_analysis_summary")
        self.assertIn("ユーザーインターフェース", analyzed.loc[0, "text_normalized"])
        self.assertGreaterEqual(summary["normalization_replacement_count"], 2)
        self.assertGreaterEqual(summary["removed_stopword_count"], 1)
        self.assertNotIn("良い", analyzed.loc[0, "tokens"])

    def test_train_test_and_cross_validation_metrics_are_saved(self):
        rows = []
        for i in range(24):
            rows.append({
                'text': f"サービス 価格 品質 {i}",
                'satisfaction': 5 if i % 3 == 0 else (3 if i % 3 == 1 else 1),
                'gender': 'Male' if i % 2 == 0 else 'Female',
                'age_group': ['20s', '30s', '40s'][i % 3],
                'will_recommend': 1 if i % 2 == 0 else 0
            })
        df = pd.DataFrame(rows)
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        config.model.test_size = 0.25
        config.model.random_state = 13
        config.model.cv_folds = 3
        pipeline = ProfileCorePipeline(config=config)

        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        quant1_metrics = context.get_artifact("quant1_satisfaction_metrics")
        quant2_metrics = context.get_artifact("quant2_will_recommend_metrics")
        quant1_diagnostics = context.get_artifact("quant1_satisfaction_diagnostics")
        quant2_diagnostics = context.get_artifact("quant2_will_recommend_diagnostics")

        self.assertEqual(quant1_metrics["test_metrics"]["status"], "completed")
        self.assertEqual(quant1_metrics["cv_metrics"]["status"], "completed")
        self.assertIn("r_squared", quant1_metrics["test_metrics"])
        self.assertIn("r_squared_mean", quant1_metrics["cv_metrics"])

        self.assertEqual(quant2_metrics["test_metrics"]["status"], "completed")
        self.assertEqual(quant2_metrics["cv_metrics"]["status"], "completed")
        self.assertIn("accuracy", quant2_metrics["test_metrics"])
        self.assertIn("accuracy_mean", quant2_metrics["cv_metrics"])
        self.assertIn("strict_quantification_gap", quant1_diagnostics["spec"])
        self.assertIn("strict_quantification_gap", quant2_diagnostics["spec"])

    def test_report_formats_model_metrics_sections(self):
        report_path = "output/profilecore_analysis_report.md"
        if os.path.exists(report_path):
            os.remove(report_path)

        rows = []
        for i in range(24):
            rows.append({
                'text': f"サービス 価格 品質 {i}",
                'satisfaction': 5 if i % 3 == 0 else (3 if i % 3 == 1 else 1),
                'gender': 'Male' if i % 2 == 0 else 'Female',
                'age_group': ['20s', '30s', '40s'][i % 3],
                'will_recommend': 1 if i % 2 == 0 else 0
            })
        df = pd.DataFrame(rows)
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        config.model.cv_folds = 3
        pipeline = ProfileCorePipeline(config=config)

        pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        with open(report_path, "r", encoding="utf-8") as f:
            report = f.read()
        self.assertIn("#### Training Metrics", report)
        self.assertIn("#### Test Metrics", report)
        self.assertIn("#### Cross-Validation Metrics", report)
        self.assertIn("##### Confusion Matrix", report)

    def test_external_text_resource_files_are_loaded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stopwords_path = os.path.join(tmpdir, "stopwords.txt")
            normalization_path = os.path.join(tmpdir, "normalization.json")
            config_path = os.path.join(tmpdir, "config.json")
            with open(stopwords_path, "w", encoding="utf-8") as f:
                f.write("良い\n")
            with open(normalization_path, "w", encoding="utf-8") as f:
                json.dump({"UI": "ユーザーインターフェース"}, f, ensure_ascii=False)
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump({
                    "text": {
                        "stopwords_path": "stopwords.txt",
                        "normalization_map_path": "normalization.json"
                    },
                    "report": {
                        "enable_visualizations": False
                    }
                }, f, ensure_ascii=False)

            config = ProfileCoreConfig.from_json(config_path)

        self.assertIn("良い", config.text.stopwords)
        self.assertEqual(config.text.normalization_map["UI"], "ユーザーインターフェース")

    def test_cli_runs_from_csv_and_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "survey.csv")
            config_path = os.path.join(tmpdir, "config.json")
            output_dir = os.path.join(tmpdir, "output")
            df = pd.DataFrame({
                'text': ["サービスが良い", "価格が高い", "サポートが早い", "UIが使いやすい"],
                'satisfaction': [5, 2, 4, 5],
                'gender': ['Male', 'Female', 'Male', 'Female'],
                'age_group': ['20s', '30s', '40s', '20s'],
                'will_recommend': [1, 0, 1, 1]
            })
            df.to_csv(csv_path, index=False, encoding="utf-8")
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump({
                    "report": {
                        "output_dir": output_dir,
                        "report_filename": "cli_report.md",
                        "enable_visualizations": False
                    },
                    "model": {
                        "enable_train_test_split": False,
                        "enable_cross_validation": False
                    }
                }, f)

            exit_code = cli_main([
                "--input-csv", csv_path,
                "--config", config_path,
                "--text-col", "text",
                "--q1-target", "satisfaction",
                "--q1-features", "gender,age_group",
                "--q2-target", "will_recommend",
                "--q2-features", "gender,age_group",
            ])

            self.assertEqual(exit_code, 0)
            self.assertTrue(os.path.exists(os.path.join(output_dir, "cli_report.md")))

    def test_report_contains_key_findings(self):
        report_path = "output/profilecore_analysis_report.md"
        if os.path.exists(report_path):
            os.remove(report_path)
        df = pd.DataFrame({
            'text': ["", "", "良い"],
            'satisfaction': [5, 3, 1],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 0, 1]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        pipeline = ProfileCorePipeline(config=config)
        context = pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        self.assertIn("summary_insights", context.artifacts)
        with open(report_path, "r", encoding="utf-8") as f:
            report = f.read()
        self.assertIn("### Key Findings", report)
        self.assertIn("分析対象が", report)

    def test_technical_key_findings_profile(self):
        report_path = "output/profilecore_analysis_report.md"
        if os.path.exists(report_path):
            os.remove(report_path)
        df = pd.DataFrame({
            'text': ["", "", "良い"],
            'satisfaction': [5, 3, 1],
            'gender': ['Male', 'Female', 'Male'],
            'age_group': ['20s', '30s', '40s'],
            'will_recommend': [1, 0, 1]
        })
        config = ProfileCoreConfig()
        config.report.enable_visualizations = False
        config.report.insight_profile = "technical"
        pipeline = ProfileCorePipeline(config=config)
        pipeline.run_survey_analysis(
            df,
            text_col='text',
            q1_target='satisfaction',
            q1_features=['gender', 'age_group'],
            q2_target='will_recommend',
            q2_features=['gender', 'age_group']
        )

        with open(report_path, "r", encoding="utf-8") as f:
            report = f.read()
        self.assertIn("Sample size is small", report)

    def test_cli_lists_columns_and_writes_config_template(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "survey.csv")
            template_path = os.path.join(tmpdir, "template.json")
            df = pd.DataFrame({
                "text": ["良い"],
                "satisfaction": [5],
                "gender": ["Male"],
                "age_group": ["20s"],
                "will_recommend": [1],
            })
            df.to_csv(csv_path, index=False, encoding="utf-8")

            self.assertEqual(cli_main(["--input-csv", csv_path, "--list-columns"]), 0)
            self.assertEqual(cli_main(["--write-config-template", template_path]), 0)

            self.assertTrue(os.path.exists(template_path))
            config = ProfileCoreConfig.from_json(template_path)
            self.assertIsInstance(config, ProfileCoreConfig)

    def test_pca_scatter_uses_configured_color_column(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({
                'text': ["サービスが良い", "価格が高い", "サポートが早い", "UIが使いやすい", "品質が良い", "価格が安い"],
                'satisfaction': [5, 2, 4, 5, 4, 3],
                'gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
                'age_group': ['20s', '30s', '40s', '20s', '30s', '40s'],
                'will_recommend': [1, 0, 1, 1, 1, 0]
            })
            config = ProfileCoreConfig()
            config.report.output_dir = os.path.join(tmpdir, "output")
            config.report.enable_visualizations = True
            config.report.pca_color_col = "will_recommend"
            config.report.figure_format = "svg"
            config.report.figure_width = 6.0
            config.report.figure_height = 4.0
            config.report.positive_color = "#123456"
            config.report.negative_color = "#654321"
            config.model.enable_train_test_split = False
            config.model.enable_cross_validation = False
            pipeline = ProfileCorePipeline(config=config)

            context = pipeline.run_survey_analysis(
                df,
                text_col='text',
                q1_target='satisfaction',
                q1_features=['gender', 'age_group'],
                q2_target='will_recommend',
                q2_features=['gender', 'age_group']
            )

            pca_visualization = context.get_artifact("pca_visualization")
            self.assertEqual(pca_visualization["color_column"], "will_recommend")
            self.assertTrue(os.path.exists(os.path.join(config.report.output_dir, "figures", "pca_scatter.svg")))
            self.assertTrue(os.path.exists(os.path.join(config.report.output_dir, "figures", "pca_explained_variance.svg")))
            self.assertTrue(os.path.exists(os.path.join(config.report.output_dir, "figures", "class_distribution_will_recommend.svg")))

    def test_use_case_example_files_exist(self):
        examples_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")
        expected = [
            "voc_reviews.csv",
            "voc_config.json",
            "support_tickets.csv",
            "support_config.json",
            "README.md",
        ]
        for path in expected:
            full_path = os.path.join(examples_dir, path)
            self.assertTrue(os.path.exists(full_path), full_path)

    def test_config_validation_reports_errors(self):
        config = ProfileCoreConfig()
        config.feature.pca_components = 0
        config.model.test_size = 1.5
        errors = config.validate()
        self.assertTrue(any("feature.pca_components" in error for error in errors))
        self.assertTrue(any("model.test_size" in error for error in errors))

    def test_cli_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "survey.csv")
            df = pd.DataFrame({
                "text": ["良い"],
                "satisfaction": [5],
                "gender": ["Male"],
                "will_recommend": [1],
            })
            df.to_csv(csv_path, index=False, encoding="utf-8")

            with self.assertRaises(SystemExit):
                cli_main([
                    "--input-csv", csv_path,
                    "--text-col", "text",
                    "--q1-target", "satisfaction",
                    "--q1-features", "gender,age_group",
                    "--q2-target", "will_recommend",
                    "--q2-features", "gender",
                ])

if __name__ == "__main__":
    unittest.main()
