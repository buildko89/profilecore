# ProfileCore: Quantitative & Text Analysis Pipeline

ProfileCoreは、テキストデータとカテゴリデータの高度な統合分析を実現するためのPythonフレームワークです。
アンケートデータ等の構造化データに対し、テキストクリーニング、形態素解析（Sudachi）、および統計学的なモデル化（林の数量化理論 I類相当・II類相当）を一連のパイプラインとして実行し、最終的な分析レポートをMarkdown形式で自動出力します。

---

## システムフロー (System Flow)

ProfileCoreは、以下の図に示すような、データの入力からクリーニング、統計解析、レポート出力までのエンドツーエンドのフローを提供します。

```mermaid
graph TD
    A["Raw Data (CSV/DataFrame)"] --> B("Text Analysis")
    B --> B1["Text Cleaning"]
    B --> B2["Tokenization - Sudachi"]
    B2 --> B3["Feature Extraction - TF-IDF/PCA"]
    A --> C("Statistical Analysis")
    C --> C1["Quantification Type I: Regression"]
    C --> C2["Quantification Type II: Classification"]
    B3 & C1 & C2 --> D["Analysis Context"]
    D --> G["Rule-based Key Findings"]
    D --> H["Visualization"]
    G & H --> E["Report Generation"]
    E --> F["Markdown Report"]
```

---

## コアとなる分析手法 (Core Analytical Methods)

ProfileCoreは、アンケートの自由記述（定性データ）と選択式回答（定量・カテゴリデータ）を組み合わせた高度なプロファイリングを実現するため、以下のコア技術を採用しています。

### テキストクリーニング (Text Normalization & Cleansing)
自然言語処理の精度は、入力されるデータの品質に直結します。
* **URL/記号除去**: 自由記述データに含まれるURL、メールアドレス、絵文字、特殊記号を自動的に除去し、ノイズを削減します。
* **NFKC正規化**: UnicodeのNFKC（Normalization Form Compatibility Composition）正規化を適用することで、全角・半角の表記ゆれ（英数字、カタカナ等）を統一し、単語抽出の精度を大幅に向上させます。

### 形態素解析エンジン「Sudachi」
ビジネス用途での日本語解析においてデファクトスタンダードとなっている「Sudachi」を採用しています。
* **ビジネス標準の信頼性**: 頻繁に更新されるシステム辞書により、最新の語彙にも対応可能です。
* **柔軟な分割単位**: 複数の分割モード（Short/Middle/Long）をサポートしており、分析の目的に応じて「複合名詞を分割するか、ひとまとめにするか」を柔軟に制御できます。
* **特定品詞の抽出**: 文脈把握において重要度の高い「名詞」「動詞」「形容詞」を優先的に抽出することで、ユーザーの意図を効率的に特徴量化します。

### テキスト特徴量抽出 (Feature Extraction)
抽出された単語群を、統計的に扱いやすい数値形式に変換します。
* **TF-IDF**: 単語の出現頻度と希少性を考慮し、テキストの特徴を数値化します。
* **PCA (主成分分析)**: 高次元のテキストデータを、情報の損失を最小限に抑えつつ2次元等の低次元に圧縮します。これにより、回答者の傾向を散布図などで可視化することが可能になります。

### 林の数量化理論相当 (Hayashi-style Quantification Methods)
日本のマーケティング調査において長年使われてきた数量化理論の考え方に近い、解釈性重視の統計処理を組み込んでいます。Type I相当はカテゴリ変数をダミー化した線形回帰、Type II相当はロジスティック回帰を使います。厳密な数量化理論そのものではなく、カテゴリデータを実務的に数値化して要因分析するための実装です。

---

## ディレクトリ構成

プロジェクトの内部構造は、役割ごとに明確にモジュール化されています。

```text
profilecore/
├── core/               # 基盤システム：コンテキスト管理と基底クラス
│   ├── __init__.py
│   ├── config.py       # 実行設定のdataclassとJSON読み込み
│   ├── context.py      # データの状態保持とロギングを担当
│   ├── insights.py     # Executive Summary向けの簡易所見生成
│   ├── quality.py      # データ品質サマリー
│   └── module.py       # 各分析モジュールの基底クラス
├── io/                 # 入出力：レポート出力
│   ├── __init__.py
│   ├── exporter.py     # Markdown形式のレポート生成
│   └── visualizer.py   # レポート用画像の生成
├── pipeline/           # 実行管理：パイプライン制御
│   ├── __init__.py
│   └── runner.py       # 分析フロー全体のオーケストレーション
├── stats/              # 統計解析：定量的アプローチ
│   ├── __init__.py
│   ├── quantification.py # 林の数量化理論相当（I類・II類）の実装
│   └── quantification_spec.py # 厳密な数量化理論との差分・診断仕様
├── tests/              # テスト
│   ├── __init__.py
│   └── test_pipeline.py
└── text/               # テキスト解析：定性的アプローチ
│   ├── __init__.py
│   ├── analyzer.py     # テキストクリーニングとトークナイズの統合
│   ├── cleaner.py      # 日本語テキストの正規化・クレンジング
│   ├── dictionary.py   # stopwordsと表記ゆれ辞書
│   └── feature_extractor.py # テキスト特徴量（TF-IDF/PCA）の抽出
├── cli.py              # CSVとJSON設定から実行するCLI
└── examples/           # サンプルCSV、設定、辞書、実行例
```

---

## 使用方法 (Usage)

`ProfileCorePipeline`クラスを使用することで、複雑な分析ステップを簡潔に記述できます。

```python
from profilecore.pipeline.runner import ProfileCorePipeline
import pandas as pd

# データの準備
df = pd.read_csv("survey_data.csv")

# パイプラインの初期化と実行
pipeline = ProfileCorePipeline()
context = pipeline.run_survey_analysis(
    df=df,
    text_col="free_text_comment",
    q1_target="satisfaction_score",     # 数量化I類の目的変数
    q1_features=["age_group", "region"], # 数量化I類の説明変数
    q2_target="purchase_intent",        # 数量化II類の目的変数
    q2_features=["gender", "occupation"]  # 数量化II類の説明変数
)

print("Analysis complete. Check 'output/profilecore_analysis_report.md'")
```

## 設定ファイル

`ProfileCoreConfig.from_json(path)` を使うと、JSONファイルから実行設定を読み込めます。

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

## レポート出力

Markdownレポートには以下が含まれます。

- Executive Summary
- Key Findings
- Data Quality
- TF-IDF/PCAの解釈情報
- PCAロードingsと代表コメント
- 数量化I類相当・II類相当の結果
- 数量化理論相当の診断情報と、厳密な数量化理論との差分
- 回帰・分類の評価指標（Training / Test / Cross-Validation別）
- 警告とAppendix

可視化を有効にした場合、`output/figures/` に以下の画像を出力し、Markdownに埋め込みます。

- PCA散布図
- PCA寄与率
- TF-IDF上位語
- 欠損数
- 分類ターゲットのクラス分布
- セグメント別PCA平均
- 数量化I類相当のカテゴリスコア
- 数量化II類相当の係数

`insight_profile` は `business` または `technical` を指定できます。`business` ではレポート冒頭のKey Findingsを業務向け日本語で出力し、`technical` では実装・検証寄りの短い表現にします。

可視化では、`pca_color_col` でPCA散布図の色分け列、`figure_format` で画像形式、`figure_width` / `figure_height` で通常図のサイズ、`bar_figure_width` / `bar_figure_height` で棒グラフのサイズ、`positive_color` / `negative_color` で正負の色を指定できます。

## CLI

CSVとJSON設定ファイルから直接レポートを生成できます。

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

入力CSVの列一覧だけ確認する場合:

```powershell
python -m profilecore.cli --input-csv examples/survey_sample.csv --list-columns
```

設定テンプレートを生成する場合:

```powershell
python -m profilecore.cli --write-config-template profilecore_config.json
```

## examples

`examples/` に設定ファイルと辞書ファイル、サンプル実行スクリプトを配置しています。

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

`stopwords_path` と `normalization_map_path` は、設定JSONファイルからの相対パスとして解決されます。

用途別の実行例は `examples/README.md` にまとめています。

## テスト / CI

対応 Python: **3.14**（3.12 でも動作）。CIでは、依存関係をインストールしたうえで以下を実行します。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## 評価指標について

回帰・分類評価指標は、学習データ上の評価に加えて、条件を満たす場合にtrain/test split評価と交差検証を出力します。少数サンプル、特徴量数過多、単一クラス、クラス不均衡、分割不能なデータは警告としてレポートに出力します。

数量化I類相当は、カテゴリ変数をダミー化した線形回帰をベースにし、基準カテゴリの復元と重み付き平均によるカテゴリスコア中心化を行います。数量化II類相当はロジスティック回帰をベースにしています。レポートには、厳密な数量化理論との差分と診断情報も出力します。

## 想定用途

ProfileCore本体は、アンケート、VOC、レビュー、問い合わせログなどの初期分析を主な用途とします。市場データや金融シグナルなどへの転用は可能ですが、本体の主用途とは分けて扱う想定です。

---

## ライセンス (License)

本プロジェクトは、非商用利用向けの source-available ソフトウェアとして **PolyForm Noncommercial License 1.0.0** の下で公開されています。詳細は [LICENSE](LICENSE) ファイルをご確認ください。

商用利用、商用プロダクトへの組み込み、業務での利用、またはSaaS等での提供を希望する場合は、別途ご相談ください。

Licensed under the PolyForm Noncommercial License 1.0.0.
