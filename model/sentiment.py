from __future__ import annotations

from functools import lru_cache
from typing import Literal

import pandas as pd

try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
except ImportError as exc:
    raise ImportError("nltk is required. Install dependencies from requirements.txt") from exc

from transformers import pipeline


ROBERTA_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# The -latest model uses named labels ("Negative"/"Neutral"/"Positive").
# The older non-latest model used "LABEL_0/1/2". Handle both so the code
# stays compatible if the checkpoint is swapped back.
def _normalize_roberta_label(raw: str) -> str:
    low = raw.lower()
    if low in ("negative", "label_0"):
        return "negative"
    if low in ("neutral", "label_1"):
        return "neutral"
    if low in ("positive", "label_2"):
        return "positive"
    return "neutral"


def _ensure_vader_lexicon() -> None:
    """Download VADER lexicon once if it is missing."""
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


@lru_cache(maxsize=1)
def _vader_analyzer() -> SentimentIntensityAnalyzer:
    _ensure_vader_lexicon()
    return SentimentIntensityAnalyzer()


@lru_cache(maxsize=1)
def _roberta_pipeline():
    return pipeline("sentiment-analysis", model=ROBERTA_MODEL_NAME, tokenizer=ROBERTA_MODEL_NAME)


def _to_numeric_label(label: str, confidence: float) -> float:
    if label == "positive":
        return float(confidence)
    if label == "negative":
        return -float(confidence)
    return 0.0


def classify_text_vader(text: str) -> tuple[str, float]:
    """Return (label, score) using VADER where score is in [-1, 1]."""
    scores = _vader_analyzer().polarity_scores(text or "")
    compound = float(scores["compound"])
    if compound >= 0.05:
        return "positive", compound
    if compound <= -0.05:
        return "negative", compound
    return "neutral", compound


def classify_text_roberta(text: str) -> tuple[str, float]:
    """Return (label, score) using CardiffNLP RoBERTa."""
    output = _roberta_pipeline()(text or "", truncation=True, max_length=512)[0]
    label = _normalize_roberta_label(output["label"])
    score = _to_numeric_label(label, float(output["score"]))
    return label, score


def classify_text(text: str, method: Literal["vader", "roberta"] = "vader") -> tuple[str, float]:
    if method == "roberta":
        return classify_text_roberta(text)
    return classify_text_vader(text)


def score_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    method: Literal["vader", "roberta"] = "vader",
) -> pd.DataFrame:
    """Attach sentiment_label and sentiment_score columns to a dataframe."""
    if df.empty:
        return df.copy()

    scored = df.copy()
    labels = []
    scores = []

    for text in scored[text_col].fillna("").astype(str):
        label, score = classify_text(text, method=method)
        labels.append(label)
        scores.append(score)

    scored["sentiment_label"] = labels
    scored["sentiment_score"] = scores
    scored["sentiment_model"] = method
    return scored
