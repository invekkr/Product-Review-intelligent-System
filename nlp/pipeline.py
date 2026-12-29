"""Simple combined NLP pipeline for analyzing a single review or a batch."""

from nlp.aspect_analysis import extract_aspects
from nlp.complaint_detection import detect_complaint
from nlp.sentiment import analyze_sentiment
from nlp.topic_extraction import extract_review_topics


def analyze_review(
    review_text: str,
    review_title: str = "",
    rating: int | None = None,
    product_category: str | None = None,
) -> dict:
    """Run sentiment, aspect, complaint, and topic analysis on a single review."""
    sentiment_res = analyze_sentiment(review_text, review_title)
    aspects = extract_aspects(
        review_text=review_text,
        review_title=review_title,
        product_category=product_category,
    )
    complaint = detect_complaint(
        review_text=review_text,
        review_title=review_title,
        sentiment=sentiment_res["sentiment"],
        rating=rating,
    )
    topics = extract_review_topics(review_text, review_title)

    return {
        "sentiment": sentiment_res["sentiment"],
        "sentiment_score": sentiment_res["sentiment_score"],
        "extracted_aspects": aspects,
        "complaint_flag": complaint["complaint_flag"],
        "complaint_category": complaint["complaint_category"],
        "complaint_text": complaint["complaint_text"],
        "extracted_topics": topics,
    }
