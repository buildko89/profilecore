import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def apply_normalization_map(text: str, normalization_map: Dict[str, str]) -> Tuple[str, int]:
    """
    Replace domain-specific variants before tokenization.
    Returns the normalized text and the number of replacements applied.
    """
    if not text or not normalization_map:
        return text, 0

    replacement_count = 0
    normalized = text
    for source, target in normalization_map.items():
        if not source:
            continue
        occurrences = normalized.count(source)
        if occurrences:
            normalized = normalized.replace(source, target)
            replacement_count += occurrences
    return normalized, replacement_count


def filter_stopwords(tokens: Iterable[str], stopwords: Iterable[str]) -> Tuple[List[str], int]:
    """
    Remove exact-match stopwords from token lists.
    """
    stopword_set = {word for word in stopwords if word}
    if not stopword_set:
        token_list = list(tokens or [])
        return token_list, 0

    filtered = []
    removed_count = 0
    for token in tokens or []:
        if token in stopword_set:
            removed_count += 1
            continue
        filtered.append(token)
    return filtered, removed_count


def load_stopwords(path: str) -> List[str]:
    """
    Load stopwords from a UTF-8 text file. Blank lines and # comments are ignored.
    """
    stopwords = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            word = line.strip()
            if not word or word.startswith("#"):
                continue
            stopwords.append(word)
    return stopwords


def load_normalization_map(path: str) -> Dict[str, str]:
    """
    Load a normalization dictionary from JSON or CSV.
    JSON format: {"UI": "ユーザーインターフェース"}
    CSV format: source,target
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            values = json.load(f)
        return {str(key): str(value) for key, value in values.items()}

    mapping: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "," not in stripped:
                continue
            source, target = stripped.split(",", 1)
            source = source.strip()
            target = target.strip()
            if source:
                mapping[source] = target
    return mapping
