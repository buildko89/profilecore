from typing import List, Optional
import pandas as pd
from profilecore.core.module import AnalysisModule
from profilecore.text.cleaner import TextCleaner
from profilecore.text.dictionary import apply_normalization_map, filter_stopwords

class TextAnalyzer(AnalysisModule):
    """
    Combines text cleaning and Sudachi-based tokenization.
    Supports configurable split modes: 'A' (Short), 'B' (Middle), 'C' (Long).
    """
    def __init__(
        self,
        context,
        split_mode: str = 'C',
        allowed_pos: Optional[List[str]] = None,
        stopwords: Optional[List[str]] = None,
        normalization_map: Optional[dict] = None,
    ):
        super().__init__(context)
        self._tokenizer_obj = None
        self._split_mode_str = split_mode.upper()
        self.allowed_pos = allowed_pos or ['名詞', '動詞', '形容詞']
        self.stopwords = stopwords or []
        self.normalization_map = normalization_map or {}
        self._mode = None
        self._initialize_sudachi()

    def _initialize_sudachi(self):
        try:
            from sudachipy import dictionary, tokenizer
            sudachi_dict = dictionary.Dictionary()
            # SudachiPy >= 0.7 deprecates Dictionary.create() in favor of tokenizer();
            # older releases (<= 0.6.x) only provide create().
            make_tokenizer = getattr(sudachi_dict, "tokenizer", None) or sudachi_dict.create
            self._tokenizer_obj = make_tokenizer()
            
            # Map string mode to Sudachi constant
            mode_map = {
                'A': tokenizer.Tokenizer.SplitMode.A,
                'B': tokenizer.Tokenizer.SplitMode.B,
                'C': tokenizer.Tokenizer.SplitMode.C
            }
            self._mode = mode_map.get(self._split_mode_str, tokenizer.Tokenizer.SplitMode.C)
            self.log(f"Sudachi initialized with SplitMode: {self._split_mode_str}")
            self.context.set_artifact("tokenizer_status", {
                "engine": "sudachi",
                "split_mode": self._split_mode_str,
                "allowed_pos": self.allowed_pos,
                "stopword_count": len(self.stopwords),
                "normalization_rule_count": len(self.normalization_map),
                "fallback": False
            })
        except ImportError:
            self.log("WARNING: SudachiPy is not installed. Falling back to simple whitespace split.")
            self.context.set_artifact("tokenizer_status", {
                "engine": "whitespace",
                "split_mode": None,
                "allowed_pos": self.allowed_pos,
                "stopword_count": len(self.stopwords),
                "normalization_rule_count": len(self.normalization_map),
                "fallback": True,
                "reason": "SudachiPy is not installed"
            })
        except Exception as e:
            self.log(f"WARNING: Failed to initialize Sudachi dictionary: {e}. Falling back to simple whitespace split.")
            self.context.set_artifact("tokenizer_status", {
                "engine": "whitespace",
                "split_mode": None,
                "allowed_pos": self.allowed_pos,
                "stopword_count": len(self.stopwords),
                "normalization_rule_count": len(self.normalization_map),
                "fallback": True,
                "reason": str(e)
            })

    def run(self, input_key: str, text_col: str):
        df = self.context.get_data(input_key)
        if df is None:
            self.context.add_warning(f"Text analysis skipped: dataframe '{input_key}' was not found.")
            return

        if text_col not in df.columns:
            self.context.add_warning(f"Text analysis skipped: text column '{text_col}' was not found.")
            self.context.set_data(f"{input_key}_analyzed", df.copy())
            return
        
        self.log(f"Starting text analysis on column: {text_col}")
        
        # 1. Clean Text
        cleaner = TextCleaner()
        df = df.copy()
        df[f'{text_col}_cleaned'] = df[text_col].apply(
            lambda value: cleaner.clean(value if isinstance(value, str) else "")
        )
        normalization_counts = []
        normalized_texts = []
        for value in df[f'{text_col}_cleaned']:
            normalized, count = apply_normalization_map(value, self.normalization_map)
            normalized_texts.append(normalized)
            normalization_counts.append(count)
        df[f'{text_col}_normalized'] = normalized_texts

        empty_cleaned_count = int((df[f'{text_col}_cleaned'].str.strip() == "").sum())
        
        # 2. Tokenize (Sudachi)
        if self._tokenizer_obj is None:
            self.log("CRITICAL: Text analysis will be low quality due to missing tokenizer.")
            
        tokenized = []
        removed_stopword_counts = []
        for value in df[f'{text_col}_normalized']:
            tokens = self._tokenize(value)
            filtered_tokens, removed_count = filter_stopwords(tokens, self.stopwords)
            tokenized.append(filtered_tokens)
            removed_stopword_counts.append(removed_count)
        df['tokens'] = tokenized

        self.context.set_artifact("text_analysis_summary", {
            "text_column": text_col,
            "row_count": int(len(df)),
            "empty_cleaned_count": empty_cleaned_count,
            "normalization_rule_count": len(self.normalization_map),
            "normalization_replacement_count": int(sum(normalization_counts)),
            "stopword_count": len(self.stopwords),
            "removed_stopword_count": int(sum(removed_stopword_counts)),
        })
        
        self.context.set_data(f"{input_key}_analyzed", df)
        self.log("Text analysis complete.")

    def _tokenize(self, text: str) -> List[str]:
        if pd.isna(text) or not text:
            return []
        
        if self._tokenizer_obj is None:
            return self._fallback_tokenize(text)

        # Extract Nouns, Verbs, Adjectives (Dictionary forms)
        tokens = []
        for m in self._tokenizer_obj.tokenize(text, self._mode):
            pos = m.part_of_speech()[0]
            if pos in self.allowed_pos:
                tokens.append(m.dictionary_form())
        return tokens

    def _fallback_tokenize(self, text: str) -> List[str]:
        tokens = []
        stopwords = sorted((word for word in self.stopwords if word), key=len, reverse=True)
        for chunk in text.split():
            parts = [chunk]
            for stopword in stopwords:
                next_parts = []
                for part in parts:
                    if part == stopword:
                        next_parts.append(part)
                        continue
                    split_parts = part.split(stopword)
                    for index, split_part in enumerate(split_parts):
                        if split_part:
                            next_parts.append(split_part)
                        if index < len(split_parts) - 1:
                            next_parts.append(stopword)
                parts = next_parts
            tokens.extend(parts)
        return tokens
