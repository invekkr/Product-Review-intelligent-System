"""Sentiment classification using NLTK VADER.

We classify review text directly instead of copying star ratings. Star ratings
are only used afterward to compare agreement and highlight mixed feedback.
"""

from nltk.sentiment import SentimentIntensityAnalyzer

from nlp.preprocessing import clean_text

_sia = None


def _get_analyzer() -> SentimentIntensityAnalyzer:
    global _sia
    if _sia is None:
        _sia = SentimentIntensityAnalyzer()
    return _sia


def analyze_sentiment(review_text: str, review_title: str = "") -> dict:
    """Return sentiment label ('Positive', 'Neutral', 'Negative') and compound score."""
    combined = f"{review_title}. {review_text}".strip() if review_title else review_text
    # Keep original casing and exclamation marks because VADER uses them for intensity
    cleaned = clean_text(combined, keep_case=True)
    if not cleaned:
        return {"sentiment": "Neutral", "sentiment_score": 0.0}

    scores = _get_analyzer().polarity_scores(cleaned)
    compound = round(float(scores["compound"]), 4)

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "sentiment": label,
        "sentiment_score": compound,
    }


def rating_to_sentiment(rating: int) -> str:
    """Map star rating to a baseline label for validation against VADER output."""
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"
