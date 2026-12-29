"""Topic extraction using TF-IDF and readable category-aware keyword grouping."""

from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp.preprocessing import preprocess_for_topics


# Map common domain terms into human-friendly topic labels
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "Battery & Charging": ["battery", "charge", "charging", "charger", "power", "cord", "cable"],
    "Screen & Display": ["screen", "display", "brightness", "monitor", "glare", "touch", "resolution"],
    "Audio & Sound": ["sound", "audio", "speaker", "speakers", "bass", "volume", "mic", "microphone", "music"],
    "Camera & Video": ["camera", "photo", "photos", "video", "picture", "lens"],
    "Connectivity & Setup": ["bluetooth", "wifi", "connect", "connection", "pair", "pairing", "setup", "app", "usb"],
    "Fit & Sizing": ["fit", "fits", "size", "sizing", "tight", "loose", "comfortable", "comfort", "small", "large"],
    "Fabric & Style": ["fabric", "material", "soft", "color", "style", "cute", "stitching", "zipper", "wash", "wear"],
    "Kitchen & Cleaning": ["clean", "cleaning", "wash", "dishwasher", "coffee", "cook", "kitchen", "heat", "blade", "lid"],
    "Durability & Quality": ["quality", "sturdy", "durable", "broke", "broken", "flimsy", "lasted", "solid", "heavy"],
    "Scent & Skincare": ["scent", "smell", "smells", "fragrance", "skin", "hair", "moisturizer", "lotion", "face", "cream", "dry", "sensitive"],
    "Packaging & Delivery": ["package", "packaging", "damaged", "arrived", "box", "shipping", "delivery", "bottle", "leak", "leaked"],
    "Book Story & Reading": ["book", "story", "plot", "author", "characters", "read", "reading", "pages", "writing", "chapter", "series"],
    "Outdoor & Workout Gear": ["workout", "gym", "running", "trail", "camping", "tent", "hike", "bike", "ball", "grip", "weight"],
    "Price & Value": ["price", "value", "worth", "money", "cheap", "expensive", "deal", "affordable"],
    "Returns & Service": ["return", "returned", "refund", "warranty", "replacement", "service", "seller"],
}


def extract_review_topics(review_text: str, review_title: str = "", max_topics: int = 3) -> list[str]:
    """Assign up to `max_topics` readable topic labels to a single review."""
    combined = f"{review_title} {review_text}".strip()
    tokens = set(preprocess_for_topics(combined).split())
    if not tokens:
        return []

    hits = []
    for topic, keywords in TOPIC_KEYWORDS.items():
        overlap = sum(1 for kw in keywords if kw in tokens)
        if overlap > 0:
            hits.append((topic, overlap))

    hits.sort(key=lambda x: x[1], reverse=True)
    return [topic for topic, _ in hits[:max_topics]]


def extract_corpus_tfidf_terms(texts: list[str], top_n: int = 10) -> list[dict]:
    """Return top TF-IDF unigrams/bigrams across a collection of reviews."""
    cleaned = [preprocess_for_topics(t) for t in texts if t and str(t).strip()]
    cleaned = [c for c in cleaned if len(c) >= 3]
    if len(cleaned) < 2:
        return []

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2 if len(cleaned) >= 10 else 1,
        max_df=0.85,
        max_features=1500,
    )
    try:
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError:
        return []

    feature_names = vectorizer.get_feature_names_out()
    mean_scores = matrix.mean(axis=0).A1
    ranked_indices = mean_scores.argsort()[::-1][:top_n]
    return [
        {"term": str(feature_names[idx]), "score": round(float(mean_scores[idx]), 4)}
        for idx in ranked_indices
        if mean_scores[idx] > 0
    ]


def aggregate_topics(topic_lists: list[list[str]], top_n: int = 10) -> list[dict]:
    """Count recurring assigned topics across a set of analyzed reviews."""
    counter: Counter = Counter()
    for topics in topic_lists:
        if isinstance(topics, list):
            counter.update(topics)
    return [{"topic": name, "count": count} for name, count in counter.most_common(top_n)]
