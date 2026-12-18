"""Word / character error rates with substitution-deletion-insertion counts.

WER = (S + D + I) / N_ref_words ;  Word accuracy = 1 - WER
CER = (S + D + I) / N_ref_chars (Levenshtein over characters)
"""
from __future__ import annotations
import re
import unicodedata


def normalize(text: str, keep_case=False, keep_punct=False) -> str:
    text = unicodedata.normalize('NFKC', text)
    if not keep_case:
        text = text.lower()
    if not keep_punct:
        text = re.sub(r"[^\w\s']", ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _edit_counts(ref, hyp):
    """Levenshtein DP returning (S, D, I) for sequences ref -> hyp."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            S += 0 if ref[i - 1] == hyp[j - 1] else 1; i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1
    return S, D, I


def wer(reference: str, hypothesis: str, **kw) -> dict:
    r = normalize(reference, **kw).split(); h = normalize(hypothesis, **kw).split()
    S, D, I = _edit_counts(r, h)
    n = max(1, len(r))
    rate = (S + D + I) / n
    return {'wer': rate, 'word_accuracy': 1 - rate, 'S': S, 'D': D, 'I': I, 'ref_words': len(r)}


def cer(reference: str, hypothesis: str, **kw) -> dict:
    r = normalize(reference, **kw); h = normalize(hypothesis, **kw)
    S, D, I = _edit_counts(list(r), list(h))
    n = max(1, len(r))
    return {'cer': (S + D + I) / n, 'S': S, 'D': D, 'I': I, 'ref_chars': len(r)}
