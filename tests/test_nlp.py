"""Unit tests for preprocessing, sentiment, aspect analysis, complaints, and topics."""

from nlp.aspect_analysis import extract_aspects
from nlp.complaint_detection import detect_complaint
from nlp.pipeline import analyze_review
from nlp.preprocessing import clean_text, preprocess_for_topics, tokenize
from nlp.sentiment import analyze_sentiment
from nlp.topic_extraction import aggregate_topics, extract_corpus_tfidf_terms, extract_review_topics


def test_clean_text_and_negation_preserved():
    raw = "<b>Great</b> product! However, it does not work properly. https://example.com"
    cleaned = clean_text(raw, keep_case=True)
    assert "<b>" not in cleaned
    assert "https://" not in cleaned
    assert "not" in cleaned

    tokens = tokenize(raw, remove_stopwords=True)
    assert "not" in tokens  # negation words must survive for sentiment


def test_vader_sentiment_labels():
    pos = analyze_sentiment("I absolutely love this product, works wonderfully!", "Amazing")
    neg = analyze_sentiment("Terrible quality, completely broken and awful waste of money.", "Horrible")
    neu = analyze_sentiment("It arrived on Tuesday in a cardboard box.", "Delivery")

    assert pos["sentiment"] == "Positive"
    assert pos["sentiment_score"] > 0.05
    assert neg["sentiment"] == "Negative"
    assert neg["sentiment_score"] < -0.05
    assert neu["sentiment"] == "Neutral"


def test_electronics_mixed_aspect_sentiment():
    text = "The camera quality is excellent, but the battery drains very quickly."
    aspects = {a["aspect"]: a["sentiment"] for a in extract_aspects(text, product_category="Electronics")}
    assert aspects.get("Camera") == "Positive"
    assert aspects.get("Battery") == "Negative"


def test_category_aware_aspects_all_six_categories():
    cases = [
        ("Electronics", "The screen is bright and sound is clear."),
        ("Clothing, Shoes and Jewelry", "The fabric feels soft, though it runs small in size."),
        ("Home and Kitchen", "Very easy to clean and sturdy handle for my kitchen."),
        ("Beauty and Personal Care", "Nice scent and smooth texture on sensitive skin."),
        ("Books", "Great story and plot, well written characters, thick paper pages."),
        ("Sports and Outdoors", "Very durable, waterproof, and lightweight to carry on a hike."),
    ]
    for category, text in cases:
        result = extract_aspects(text, product_category=category)
        assert len(result) >= 2, f"Expected >=2 aspects for category {category}, got {result}"


def test_complaint_detection_and_negation():
    comp = detect_complaint("Arrived damaged and stopped working after two days.", "Broken")
    assert comp["complaint_flag"] is True
    assert comp["complaint_category"] is not None

    clean = detect_complaint("No issues at all, no damage, works great!", "Perfect", sentiment="Positive", rating=5)
    assert clean["complaint_flag"] is False

    low_rating_fallback = detect_complaint("Disappointed overall with this.", "Meh", sentiment="Negative", rating=1)
    assert low_rating_fallback["complaint_flag"] is True
    assert low_rating_fallback["complaint_category"] == "General Dissatisfaction"


def test_topic_extraction_and_tfidf():
    topics = extract_review_topics("The battery charging cable stopped working and delivery arrived late.")
    assert "Battery & Charging" in topics or "Packaging & Delivery" in topics

    agg = aggregate_topics([["Battery & Charging", "Price & Value"], ["Battery & Charging"]])
    assert agg[0]["topic"] == "Battery & Charging"
    assert agg[0]["count"] == 2

    terms = extract_corpus_tfidf_terms(
        [
            "Great battery life and fast charging cable",
            "Battery drains too fast when screen brightness is high",
            "Screen display is clear and charging is slow",
        ],
        top_n=5,
    )
    assert len(terms) > 0
    assert "term" in terms[0] and "score" in terms[0]


def test_combined_pipeline():
    res = analyze_review(
        review_text="The camera quality is excellent, but the battery drains very quickly.",
        review_title="Mixed feelings",
        rating=3,
        product_category="Electronics",
    )
    assert res["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert res["complaint_flag"] is True
    assert res["complaint_category"] == "Battery / Charging Issue"
    assert isinstance(res["extracted_aspects"], list)
    assert isinstance(res["extracted_topics"], list)
    assert preprocess_for_topics("This is a wonderful book") != ""
