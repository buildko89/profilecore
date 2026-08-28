"""String metrics and entropy analysis module for threat hunting and supply chain security.

Provides Shannon Entropy calculation (for DNS exfiltration & obfuscation detection)
and Levenshtein Distance / Similarity (for typo-squatting and homoglyph detection).
"""
from __future__ import annotations

import math
from typing import Dict, Optional


def calculate_shannon_entropy(text: Optional[str]) -> float:
    """Calculate Shannon Entropy of a string.

    Higher entropy indicates more randomness (e.g., encoded DNS exfiltration,
    obfuscated payloads, or DGA domains).
    Formula: H(X) = -sum(p(x) * log2(p(x)))

    Returns:
        float: Entropy value (typically between 0.0 and 8.0 for byte/char sets).
    """
    if not text:
        return 0.0

    length = len(text)
    if length <= 1:
        return 0.0

    counts: Dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1

    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)

    return round(float(entropy), 4)


def calculate_levenshtein_distance(s1: Optional[str], s2: Optional[str]) -> int:
    """Calculate Levenshtein (edit) distance between two strings.

    Minimum number of single-character edits (insertions, deletions, substitutions)
    required to change s1 into s2.

    Returns:
        int: Edit distance.
    """
    if s1 is None:
        s1 = ""
    if s2 is None:
        s2 = ""

    if s1 == s2:
        return 0

    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m

    # Use 2-row memory optimized DP
    prev_row = list(range(n + 1))
    current_row = [0] * (n + 1)

    for i in range(1, m + 1):
        current_row[0] = i
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            current_row[j] = min(
                prev_row[j] + 1,        # deletion
                current_row[j - 1] + 1,    # insertion
                prev_row[j - 1] + cost     # substitution
            )
        prev_row = list(current_row)

    return current_row[n]


def calculate_levenshtein_similarity(s1: Optional[str], s2: Optional[str]) -> float:
    """Calculate normalized similarity ratio (0.0 to 1.0) based on Levenshtein distance.

    Formula: 1.0 - (distance / max(len(s1), len(s2)))

    Returns:
        float: Similarity between 0.0 and 1.0.
    """
    if s1 is None or s2 is None:
        return 0.0
    if s1 == s2:
        return 1.0

    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0

    dist = calculate_levenshtein_distance(s1, s2)
    similarity = 1.0 - (dist / max_len)
    return round(max(0.0, min(1.0, float(similarity))), 4)


def is_homoglyph_or_typo(
    domain_candidate: str,
    legitimate_domain: str,
    max_distance: int = 2,
    min_length: int = 4,
) -> bool:
    """Check if domain_candidate is a suspect typo-squatting or homoglyph of legitimate_domain.

    Returns:
        bool: True if candidate is different but within max_distance edits.
    """
    if not domain_candidate or not legitimate_domain:
        return False

    c_norm = domain_candidate.lower().strip()
    l_norm = legitimate_domain.lower().strip()

    if c_norm == l_norm:
        return False

    if len(l_norm) < min_length:
        return False

    dist = calculate_levenshtein_distance(c_norm, l_norm)
    return 0 < dist <= max_distance
