# ProfileCore: Quantitative & Text Analysis Pipeline

ProfileCore is a Python framework designed for the advanced integrated analysis of text and categorical data.
It executes a series of tasks—including text cleaning, morphological analysis (Sudachi), and Hayashi-style statistical modeling (Quantification Type I-like and Type II-like methods)—as a streamlined pipeline for structured data such as survey results, automatically generating final analysis reports in Markdown format.

---

## System Flow

ProfileCore provides an end-to-end flow from data input to cleaning, statistical analysis, and report generation, as illustrated in the following diagram:

```mermaid
graph TD
    A["Raw Data (CSV/DataFrame)"] --> B("Text Analysis")
    B --> B1["Text Cleaning"]
    B --> B2["Tokenization - Sudachi"]
    B2 --> B3["Feature Extraction - TF-IDF/PCA"]
    A --> C("Statistical Analysis")
    C --> C1["Quantification Theory Type I: Regression"]
    C --> C2["Quantification Theory Type II: Classification"]
    B3 & C1 & C2 --> D["Analysis Context"]
    D --> E["Report Generation"]
    E --> F["Markdown Report"]
```

---

## Core Analytical Methods

ProfileCore employs the following core technologies to achieve sophisticated profiling by combining open-ended survey responses (qualitative data) with multiple-choice answers (quantitative/categorical data).

### Text Normalization & Cleansing
The accuracy of natural language processing is directly linked to the quality of the input data.
* **URL/Symbol Removal**: Automatically removes URLs, email addresses, emojis, and special symbols from open-ended responses to reduce noise.
* **NFKC Normalization**: Applies Unicode NFKC (Normalization Form Compatibility Composition) to unify variations in full-width/half-width characters (alphanumerics, Katakana, etc.), significantly improving word extraction precision.

### Morphological Analysis Engine: "Sudachi"
We utilize "Sudachi," the de facto standard for Japanese text analysis in business applications.
* **Business-Grade Reliability**: The frequently updated system dictionary ensures support for the latest vocabulary.
* **Flexible Split Units**: Supports multiple split modes (Short/Middle/Long), allowing flexible control over whether to split or keep compound nouns together based on the analysis objective.
* **Specific Part-of-Speech Extraction**: Prioritizes the extraction of nouns, verbs, and adjectives—critical for context understanding—to efficiently transform user intent into features.

### Text Feature Extraction
Converts extracted words into a statistical-friendly numerical format.
* **TF-IDF**: Numericalizes text features by considering term frequency and inverse document frequency.
* **PCA (Principal Component Analysis)**: Compresses high-dimensional text data into lower dimensions (e.g., 2D) while minimizing information loss. This enables visualization of respondent trends through scatter plots.

### Hayashi-style Quantification Methods
Includes interpretable statistical processing inspired by Hayashi's Quantification Theory, which has a long-standing track record in Japanese marketing research. The Type I-like implementation uses linear regression with dummy-coded categorical variables. The Type II-like implementation uses logistic regression. These are practical, Hayashi-style implementations for categorical factor analysis, not strict reproductions of the original theory.

---

## Directory Structure

The internal structure of the project is clearly modularized by role.

```text
profilecore/
├── core/               # Foundation: Context management and base classes
│   ├── __init__.py
│   ├── config.py       # Runtime config dataclasses and JSON loading
│   ├── context.py      # Responsible for data state maintenance and logging
│   ├── quality.py      # Data quality summary
│   └── module.py       # Base classes for each analysis module
├── io/                 # Input/Output: Report export
│   ├── __init__.py
│   ├── exporter.py     # Markdown report generation
│   └── visualizer.py   # Figure generation for reports
├── pipeline/           # Execution Management: Pipeline control
│   ├── __init__.py
│   └── runner.py       # Orchestration of the entire analysis flow
├── stats/              # Statistical Analysis: Quantitative approach
│   ├── __init__.py
│   └── quantification.py # Implementation of Hayashi's Quantification Theory (Type I & II)
├── tests/              # Tests
│   ├── __init__.py
│   └── test_pipeline.py
└── text/               # Text Analysis: Qualitative approach
    ├── __init__.py
    ├── analyzer.py     # Integration of text cleaning and tokenization
    ├── cleaner.py      # Japanese text normalization and cleansing
    ├── dictionary.py   # Stopwords and normalization dictionary helpers
    └── feature_extractor.py # Extraction of text features (TF-IDF/PCA)
```

---

## Usage

The `ProfileCorePipeline` class allows for a concise description of complex analysis steps.

```python
from profilecore.pipeline.runner import ProfileCorePipeline
import pandas as pd

# Data preparation
df = pd.read_csv("survey_data.csv")

# Pipeline initialization and execution
pipeline = ProfileCorePipeline()
context = pipeline.run_survey_analysis(
    df=df,
    text_col="free_text_comment",
    q1_target="satisfaction_score",     # Target variable for Quantification Type I
    q1_features=["age_group", "region"], # Explanatory variables for Quantification Type I
    q2_target="purchase_intent",        # Target variable for Quantification Type II
    q2_features=["gender", "occupation"]  # Explanatory variables for Quantification Type II
)

print("Analysis complete. Check 'output/profilecore_analysis_report.md'")
```

## Configuration

Use `ProfileCoreConfig.from_json(path)` to load runtime settings from JSON.

```json
{
  "text": {
    "sudachi_split_mode": "C",
    "allowed_pos": ["名詞", "動詞", "形容詞"],
    "stopwords_path": "examples/stopwords.txt",
    "stopwords": ["する", "ある", "こと"],
    "normalization_map_path": "examples/normalization_map.json",
    "normalization_map": {
      "UI": "ユーザーインターフェース",
      "問い合わせ対応": "サポート"
    }
  },
  "feature": {
    "pca_components": 2,
    "tfidf_min_df": 1,
    "tfidf_max_df": 1.0,
    "ngram_range": [1, 1]
  },
  "report": {
    "output_dir": "output",
    "report_filename": "profilecore_analysis_report.md",
    "enable_visualizations": true,
    "matplotlib_font_family": "Yu Gothic",
    "insight_profile": "business",
    "pca_color_col": "will_recommend",
    "figure_format": "png",
    "figure_dpi": 150,
    "figure_width": 7.0,
    "figure_height": 5.0,
    "bar_figure_width": 8.0,
    "bar_figure_height": 6.0,
    "pca_cmap": "tab10",
    "positive_color": "#4C78A8",
    "negative_color": "#F58518"
  },
  "model": {
    "high_cardinality_threshold": 20,
    "enable_train_test_split": true,
    "test_size": 0.25,
    "random_state": 42,
    "enable_cross_validation": true,
    "cv_folds": 5
  }
}
```

```python
from profilecore.core.config import ProfileCoreConfig
from profilecore.pipeline.runner import ProfileCorePipeline

config = ProfileCoreConfig.from_json("profilecore_config.json")
pipeline = ProfileCorePipeline(config=config)
```

## Report Output

The Markdown report includes:

- Executive Summary
- Key Findings
- Data Quality
- TF-IDF/PCA interpretation details
- PCA loadings and representative comments
- Quantification Type I-like and Type II-like results
- Regression and classification metrics split by Training / Test / Cross-Validation
- Warnings and Appendix

When visualizations are enabled, ProfileCore writes figures such as PCA scatter plots, top TF-IDF terms, category scores, and classification coefficients to `output/figures/` and embeds them in the Markdown report.

## CLI

You can generate a report directly from a CSV file and JSON config.

```powershell
python -m profilecore.cli `
  --input-csv survey.csv `
  --config examples/profilecore_config.json `
  --text-col text `
  --q1-target satisfaction `
  --q1-features gender,age_group `
  --q2-target will_recommend `
  --q2-features gender,age_group
```

To inspect input CSV columns:

```powershell
python -m profilecore.cli --input-csv examples/survey_sample.csv --list-columns
```

To generate a config template:

```powershell
python -m profilecore.cli --write-config-template profilecore_config.json
```

## examples

The `examples/` directory contains a sample config, dictionary files, and an executable sample script.

- `examples/profilecore_config.json`
- `examples/survey_sample.csv`
- `examples/stopwords.txt`
- `examples/normalization_map.json`
- `examples/run_example.py`
- `examples/voc_reviews.csv`
- `examples/voc_config.json`
- `examples/support_tickets.csv`
- `examples/support_config.json`
- `examples/README.md`

`stopwords_path` and `normalization_map_path` are resolved relative to the JSON config file.

`insight_profile` can be `business` or `technical`. `business` writes Japanese business-facing Key Findings, while `technical` uses shorter implementation and validation oriented messages.

For visualizations, `pca_color_col` controls the PCA scatter color column, `figure_format` controls the output image format, `figure_width` / `figure_height` control standard figure size, `bar_figure_width` / `bar_figure_height` control bar chart size, and `positive_color` / `negative_color` control positive and negative bar colors.

ProfileCore also outputs figures for PCA explained variance, missing values, class distribution, and segment-level PCA means. Quantification sections include diagnostics that document the current implementation and the remaining gaps from strict Hayashi quantification methods.

## Testing / CI

Supported Python: **3.14** (3.12 also works). For CI, install dependencies and run the unittest suite.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Evaluation Metrics

Regression and classification metrics include training-data evaluation plus train/test split and cross-validation metrics when the data can support them. Small samples, too many features, single-class targets, class imbalance, and data that cannot be split safely are reported as warnings.

## Intended Use

ProfileCore is primarily intended for initial analysis of surveys, VOC, reviews, and support logs. It can be reused for other domains, but financial or market-signal use cases should be treated separately from the core text-and-category analysis workflow.

---

## License

This project is source-available for noncommercial use under the **PolyForm Noncommercial License 1.0.0**. For more information, please see the [LICENSE](LICENSE) file.

For commercial use, integration into commercial products, business use, or provision as SaaS, please contact us separately.

Licensed under the PolyForm Noncommercial License 1.0.0.
