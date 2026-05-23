import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Tuple, Type, TypeVar


@dataclass
class TextConfig:
    sudachi_split_mode: str = "C"
    allowed_pos: List[str] = field(default_factory=lambda: ["名詞", "動詞", "形容詞"])
    stopwords: List[str] = field(default_factory=list)
    stopwords_path: str = ""
    normalization_map: Dict[str, str] = field(default_factory=dict)
    normalization_map_path: str = ""


@dataclass
class FeatureConfig:
    pca_components: int = 2
    tfidf_min_df: int = 1
    tfidf_max_df: float = 1.0
    ngram_range: Tuple[int, int] = (1, 1)


@dataclass
class ReportConfig:
    output_dir: str = "output"
    report_filename: str = "profilecore_analysis_report.md"
    enable_visualizations: bool = True
    matplotlib_font_family: str = ""
    insight_profile: str = "business"
    pca_color_col: str = ""
    figure_format: str = "png"
    figure_dpi: int = 150
    figure_width: float = 7.0
    figure_height: float = 5.0
    bar_figure_width: float = 8.0
    bar_figure_height: float = 6.0
    pca_cmap: str = "tab10"
    positive_color: str = "#4C78A8"
    negative_color: str = "#F58518"


@dataclass
class ModelConfig:
    high_cardinality_threshold: int = 20
    enable_train_test_split: bool = True
    test_size: float = 0.25
    random_state: int = 42
    enable_cross_validation: bool = True
    cv_folds: int = 5


@dataclass
class ProfileCoreConfig:
    text: TextConfig = field(default_factory=TextConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_json(cls, path: str):
        config_path = Path(path)
        with open(config_path, "r", encoding="utf-8") as f:
            values = json.load(f)
        config = cls.from_dict(values)
        config.load_external_text_resources(base_dir=config_path.parent)
        return config

    @classmethod
    def from_dict(cls, values: Dict[str, Any]):
        values = values or {}
        return cls(
            text=_dataclass_from_dict(TextConfig, values.get("text", {})),
            feature=_dataclass_from_dict(FeatureConfig, values.get("feature", {})),
            report=_dataclass_from_dict(ReportConfig, values.get("report", {})),
            model=_dataclass_from_dict(ModelConfig, values.get("model", {})),
        )

    def to_json(self, path: str):
        output_path = Path(path)
        if output_path.parent:
            output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.text.sudachi_split_mode not in {"A", "B", "C"}:
            errors.append("text.sudachi_split_mode must be one of A, B, or C.")
        if not self.text.allowed_pos:
            errors.append("text.allowed_pos must contain at least one part-of-speech label.")
        if self.feature.pca_components < 1:
            errors.append("feature.pca_components must be >= 1.")
        if self.feature.tfidf_min_df < 1:
            errors.append("feature.tfidf_min_df must be >= 1.")
        if not (0 < self.feature.tfidf_max_df <= 1.0):
            errors.append("feature.tfidf_max_df must be in the range (0, 1].")
        if len(self.feature.ngram_range) != 2 or self.feature.ngram_range[0] < 1:
            errors.append("feature.ngram_range must be a pair like [1, 1].")
        elif self.feature.ngram_range[0] > self.feature.ngram_range[1]:
            errors.append("feature.ngram_range min must be <= max.")
        if self.report.insight_profile not in {"business", "technical"}:
            errors.append("report.insight_profile must be either business or technical.")
        if self.report.figure_format.lower() not in {"png", "jpg", "jpeg", "svg", "pdf"}:
            errors.append("report.figure_format must be one of png, jpg, jpeg, svg, or pdf.")
        if self.report.figure_dpi < 72:
            errors.append("report.figure_dpi must be >= 72.")
        for key in ["figure_width", "figure_height", "bar_figure_width", "bar_figure_height"]:
            if getattr(self.report, key) <= 0:
                errors.append(f"report.{key} must be > 0.")
        if self.model.high_cardinality_threshold < 1:
            errors.append("model.high_cardinality_threshold must be >= 1.")
        if not (0 < self.model.test_size < 1):
            errors.append("model.test_size must be in the range (0, 1).")
        if self.model.cv_folds < 2:
            errors.append("model.cv_folds must be >= 2.")
        return errors

    def load_external_text_resources(self, base_dir: Path = Path(".")):
        from profilecore.text.dictionary import load_normalization_map, load_stopwords

        if self.text.stopwords_path:
            stopwords_path = _resolve_path(self.text.stopwords_path, base_dir)
            loaded_stopwords = load_stopwords(str(stopwords_path))
            self.text.stopwords = list(dict.fromkeys(self.text.stopwords + loaded_stopwords))

        if self.text.normalization_map_path:
            normalization_path = _resolve_path(self.text.normalization_map_path, base_dir)
            loaded_map = load_normalization_map(str(normalization_path))
            merged = dict(loaded_map)
            merged.update(self.text.normalization_map)
            self.text.normalization_map = merged


T = TypeVar("T")


def _dataclass_from_dict(config_type: Type[T], values: Dict[str, Any]) -> T:
    field_names = {field.name for field in fields(config_type)}
    filtered = {key: value for key, value in (values or {}).items() if key in field_names}
    if config_type is FeatureConfig and "ngram_range" in filtered:
        filtered["ngram_range"] = tuple(filtered["ngram_range"])
    return config_type(**filtered)


def _resolve_path(path: str, base_dir: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return base_dir / candidate
