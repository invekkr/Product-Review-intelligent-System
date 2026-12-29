"""Basic NLP text preprocessing helpers.

We intentionally keep negation words (not, no, never, don't, etc.) and
punctuation cues needed by VADER sentiment analysis.
"""

import html
import re
from nltk.corpus import stopwords


# Load NLTK stopwords safely, falling back to a compact built-in list if missing
try:
    _BASE_STOPWORDS = set(stopwords.words("english"))
except LookupError:
    _BASE_STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
        "been", "being", "have", "has", "had", "do", "does", "did", "this",
        "that", "these", "those", "it", "its", "i", "me", "my", "we", "our",
        "you", "your", "he", "him", "his", "she", "her", "they", "them",
        "their", "very", "just", "so", "too", "can", "will", "would", "could",
    }

# Preserve words that strongly affect sentiment polarity or complaints
NEGATION_WORDS = {
    "no", "not", "nor", "never", "none", "nothing", "nowhere", "neither",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot",
    "couldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't",
    "hasn't", "hadn't", "but", "however", "barely", "hardly",
}
TOPIC_STOPWORDS = (_BASE_STOPWORDS - NEGATION_WORDS) | {
    "br", "amp", "quot", "product", "item", "amazon", "buy", "bought",
    "purchase", "purchased", "ordered", "order", "really", "also", "one",
    "two", "get", "got", "use", "used", "using", "like", "would", "could",
    "thing", "stuff", "much", "even", "still", "back", "time", "day",
    "days", "week", "weeks", "month", "months", "year", "years", "love",
    "great", "good", "well", "nice", "best", "make", "made",
}


def strip_html(text: str) -> str:
    """Remove simple HTML tags like <br /> common in Amazon Reviews 2023 text."""
    unescaped = html.unescape(str(text or ""))
    return re.sub(r"<[^>]+>", " ", unescaped)


def clean_text(text: str, keep_case: bool = False) -> str:
    """Normalize whitespace, decode HTML entities, and remove noisy URLs/symbols."""
    cleaned = strip_html(text)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^\w\s.,!?'\-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if keep_case else cleaned.lower()


def split_sentences(text: str) -> list[str]:
    """Split review text into short clauses/sentences suitable for aspect analysis."""
    cleaned = strip_html(text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s+;\s+|\n+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase tokenization that keeps apostrophes and skips pure numbers."""
    normalized = clean_text(text, keep_case=False)
    tokens = re.findall(r"[a-z']{2,}", normalized)
    if remove_stopwords:
        return [t for t in tokens if t not in TOPIC_STOPWORDS and len(t) >= 3]
    return tokens


def preprocess_for_topics(text: str) -> str:
    """Prepare cleaned space-separated tokens for TF-IDF topic extraction."""
    tokens = tokenize(text, remove_stopwords=True)
    # Remove negation words from topic labels so themes stay readable
    tokens = [t for t in tokens if t not in NEGATION_WORDS]
    return " ".join(tokens)
