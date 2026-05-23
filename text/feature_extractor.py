from typing import Any, Dict, Iterable, List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

from profilecore.core.module import AnalysisModule
from profilecore.core.context import ProfileCoreContext


class TextFeatureExtractor(AnalysisModule):
    """
    自然言語のトークンリストからTF-IDF特徴量を抽出し、PCAによる次元圧縮を行うモジュール。
    """

    def __init__(
        self,
        context: ProfileCoreContext,
        n_components: int = 2,
        min_df: int = 1,
        max_df: float = 1.0,
        ngram_range=(1, 1)
    ):
        """
        TextFeatureExtractorを初期化する。

        Args:
            context (ProfileCoreContext): 分析コンテキスト。
            n_components (int): PCAで圧縮する主成分数。デフォルトは2。
        """
        super().__init__(context)
        self.n_components = n_components
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range

    def run(self, 
            input_key: str, 
            token_col: str = 'tokens', 
            output_prefix: str = 'pca_',
            text_col: Optional[str] = None,
            segment_cols: Optional[Iterable[str]] = None) -> None:
        """
        特徴量抽出および次元圧縮を実行する。

        Args:
            input_key (str): 対象データフレームのコンテキスト内キー。
            token_col (str): トークンリストが格納されたカラム名。デフォルトは 'tokens'。
            output_prefix (str): 追加するPCAカラムの接頭辞。デフォルトは 'pca_'。
        """
        self.log(f"Starting feature extraction for input_key: '{input_key}'")

        df = self.context.get_data(input_key)
        if df is None:
            self._skip(input_key, None, f"Dataframe with key '{input_key}' not found in context.")
            return

        df = df.copy()
        output_key = f"{input_key}_features"

        if token_col not in df.columns:
            self._skip(input_key, df, f"Token column '{token_col}' not found.")
            return

        # 1. トークンリストを半角スペース区切りの文字列に結合
        # 例: ['SQL', 'インジェクション'] -> "SQL インジェクション"
        corpus = df[token_col].apply(lambda tokens: " ".join(tokens) if isinstance(tokens, list) else "")
        non_empty_documents = int((corpus.str.strip() != "").sum())
        if non_empty_documents == 0:
            self._skip(input_key, df, "All tokenized documents are empty.")
            return

        # 2. TfidfVectorizerを用いてTF-IDF行列に変換
        vectorizer = TfidfVectorizer(
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=self.ngram_range,
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(corpus)
        except ValueError as exc:
            self._skip(input_key, df, f"TF-IDF vectorization failed: {exc}")
            return

        feature_names = vectorizer.get_feature_names_out()
        n_samples, n_features = tfidf_matrix.shape
        self.context.set_artifact("tfidf_summary", {
            "document_count": int(n_samples),
            "non_empty_document_count": non_empty_documents,
            "vocabulary_size": int(n_features),
            "non_zero_elements": int(tfidf_matrix.nnz),
            "min_df": self.min_df,
            "max_df": self.max_df,
            "ngram_range": list(self.ngram_range),
        })
        terms = [str(term) for term in feature_names]
        self.context.set_artifact("tfidf_terms", terms)
        self.context.set_artifact("top_tfidf_terms", self._top_tfidf_terms(tfidf_matrix, terms))

        if n_samples < 2 or n_features < 1:
            self._skip(input_key, df, "PCA requires at least 2 samples and 1 feature.")
            return

        actual_components = min(self.n_components, n_samples, n_features)
        if actual_components < 1:
            self._skip(input_key, df, "No valid PCA components are available.")
            return

        # 3. PCAを用いて次元圧縮
        # sklearn.decomposition.PCAは密な行列を期待するため、toarray()で変換して渡す
        pca = PCA(n_components=actual_components)
        pca_result = pca.fit_transform(tfidf_matrix.toarray())

        # 4. 圧縮結果を元のデータフレームに新しいカラムとして追加
        for i in range(actual_components):
            col_name = f"{output_prefix}{i + 1}"
            df[col_name] = pca_result[:, i]

        # 5. 寄与率の合計をロギング
        total_explained_variance = sum(pca.explained_variance_ratio_)
        self.context.set_artifact("pca_summary", {
            "requested_components": int(self.n_components),
            "actual_components": int(actual_components),
            "explained_variance_ratio": [
                float(value) for value in pca.explained_variance_ratio_
            ],
            "cumulative_explained_variance": float(total_explained_variance),
        })
        self.context.set_artifact("pca_loadings", self._pca_loadings(pca, terms))
        self.context.set_artifact(
            "pca_representative_comments",
            self._representative_comments(df, output_prefix, actual_components, text_col)
        )
        self.context.set_artifact(
            "pca_segment_means",
            self._segment_means(df, output_prefix, actual_components, segment_cols)
        )
        self.context.set_artifact("feature_extraction_status", {
            "status": "completed",
            "output_key": output_key,
        })
        self.log(f"PCA complete. Total explained variance: {total_explained_variance:.2f}")

        # 6. 更新されたデータフレームを保存
        self.context.set_data(output_key, df)
        self.log(f"Feature extraction completed successfully. Saved as '{output_key}'.")

    def _skip(self, input_key: str, df: Optional[pd.DataFrame], reason: str):
        output_key = f"{input_key}_features"
        self.context.set_artifact("feature_extraction_status", {
            "status": "skipped",
            "reason": reason,
            "output_key": output_key,
        })
        self.context.add_warning(f"Feature extraction skipped: {reason}")
        if df is not None:
            self.context.set_data(output_key, df)
        self.log(f"Feature extraction skipped. Reason: {reason}")

    def _top_tfidf_terms(self, tfidf_matrix: Any, terms: List[str], limit: int = 20) -> List[Dict[str, Any]]:
        scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
        if scores.size == 0:
            return []
        top_indices = np.argsort(scores)[::-1][:limit]
        return [
            {"term": terms[index], "score": float(scores[index])}
            for index in top_indices
            if scores[index] > 0
        ]

    def _pca_loadings(self, pca: PCA, terms: List[str], limit: int = 10) -> Dict[str, Dict[str, List[Dict[str, float]]]]:
        loadings: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
        for component_index, component in enumerate(pca.components_, start=1):
            positive_indices = np.argsort(component)[::-1][:limit]
            negative_indices = np.argsort(component)[:limit]
            loadings[f"pc{component_index}"] = {
                "positive": [
                    {"term": terms[index], "loading": float(component[index])}
                    for index in positive_indices
                ],
                "negative": [
                    {"term": terms[index], "loading": float(component[index])}
                    for index in negative_indices
                ],
            }
        return loadings

    def _representative_comments(
        self,
        df: pd.DataFrame,
        output_prefix: str,
        actual_components: int,
        text_col: Optional[str],
        limit: int = 3
    ) -> Dict[str, List[Dict[str, Any]]]:
        results: Dict[str, List[Dict[str, Any]]] = {}
        source_col = text_col if text_col in df.columns else None
        for component_index in range(1, actual_components + 1):
            col_name = f"{output_prefix}{component_index}"
            if col_name not in df.columns:
                continue
            for direction, ascending in [("negative", True), ("positive", False)]:
                key = f"pc{component_index}_{direction}"
                subset = df.sort_values(col_name, ascending=ascending).head(limit)
                results[key] = [
                    {
                        "index": int(index) if isinstance(index, (int, np.integer)) else str(index),
                        "score": float(row[col_name]),
                        "text": str(row[source_col]) if source_col else "",
                    }
                    for index, row in subset.iterrows()
                ]
        return results

    def _segment_means(
        self,
        df: pd.DataFrame,
        output_prefix: str,
        actual_components: int,
        segment_cols: Optional[Iterable[str]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        pca_cols = [f"{output_prefix}{index}" for index in range(1, actual_components + 1)]
        if not segment_cols or not all(col in df.columns for col in pca_cols):
            return {}

        results: Dict[str, List[Dict[str, Any]]] = {}
        for segment_col in segment_cols:
            if segment_col not in df.columns:
                continue
            grouped = df.groupby(segment_col, dropna=False)[pca_cols].agg(["mean", "count"])
            rows: List[Dict[str, Any]] = []
            for category, values in grouped.iterrows():
                row: Dict[str, Any] = {"category": str(category)}
                for pca_col in pca_cols:
                    row[f"{pca_col}_mean"] = float(values[(pca_col, "mean")])
                    row[f"{pca_col}_count"] = int(values[(pca_col, "count")])
                rows.append(row)
            results[segment_col] = rows
        return results
