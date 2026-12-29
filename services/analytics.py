"""Reusable aggregation queries shared by FastAPI routes and Gemini service."""

from collections import Counter
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models import Product, Review, ReviewAnalysis


def _percent(part: int, total: int) -> float:
    return round((part / total) * 100.0, 2) if total > 0 else 0.0


def _aggregate_aspects(rows) -> list[dict]:
    """Summarize positive/neutral/negative counts per product aspect."""
    buckets: dict[str, Counter] = {}
    scores: dict[str, list[float]] = {}

    for analysis in rows:
        aspects = analysis.extracted_aspects or []
        for item in aspects:
            name = item.get("aspect")
            sent = item.get("sentiment")
            score = item.get("score", 0.0)
            if not name or not sent:
                continue
            buckets.setdefault(name, Counter())[sent] += 1
            scores.setdefault(name, []).append(float(score))

    results = []
    for name, counts in buckets.items():
        mentions = sum(counts.values())
        avg_score = round(sum(scores[name]) / len(scores[name]), 4) if scores[name] else 0.0
        results.append(
            {
                "aspect": name,
                "mentions": mentions,
                "positive": counts.get("Positive", 0),
                "neutral": counts.get("Neutral", 0),
                "negative": counts.get("Negative", 0),
                "positive_pct": _percent(counts.get("Positive", 0), mentions),
                "negative_pct": _percent(counts.get("Negative", 0), mentions),
                "avg_score": avg_score,
            }
        )

    results.sort(key=lambda x: x["mentions"], reverse=True)
    return results


def _aggregate_complaints(rows) -> list[dict]:
    counter = Counter(
        a.complaint_category
        for a in rows
        if a.complaint_flag and a.complaint_category
    )
    return [{"category": cat, "count": count} for cat, count in counter.most_common()]


def _aggregate_topics(rows, top_n: int = 12) -> list[dict]:
    counter: Counter = Counter()
    for a in rows:
        for topic in a.extracted_topics or []:
            counter[topic] += 1
    return [{"topic": name, "count": count} for name, count in counter.most_common(top_n)]


def get_overview_analytics(db: Session, category: str | None = None) -> dict:
    """Return high-level KPIs, category breakdown, sentiment, aspects, complaints, and topics."""
    prod_q = db.query(Product)
    rev_q = db.query(Review)
    ana_q = db.query(ReviewAnalysis).join(Review, ReviewAnalysis.review_id == Review.id)

    if category and category != "All":
        prod_q = prod_q.filter(Product.product_category == category)
        rev_q = rev_q.filter(Review.product_category == category)
        ana_q = ana_q.filter(Review.product_category == category)

    total_products = prod_q.count()
    total_reviews = rev_q.count()
    avg_rating = rev_q.with_entities(func.avg(Review.rating)).scalar()
    avg_rating = round(float(avg_rating), 2) if avg_rating is not None else 0.0

    analyses = ana_q.all()
    analyzed_count = len(analyses)
    pos = sum(1 for a in analyses if a.sentiment == "Positive")
    neu = sum(1 for a in analyses if a.sentiment == "Neutral")
    neg = sum(1 for a in analyses if a.sentiment == "Negative")
    complaints = sum(1 for a in analyses if a.complaint_flag)

    # Category summary across all categories
    cat_rows = (
        db.query(
            Review.product_category,
            func.count(Review.id),
            func.avg(Review.rating),
        )
        .group_by(Review.product_category)
        .order_by(func.count(Review.id).desc())
        .all()
    )
    categories_breakdown = [
        {
            "category": cat,
            "review_count": int(cnt),
            "avg_rating": round(float(avg), 2) if avg is not None else 0.0,
        }
        for cat, cnt, avg in cat_rows
    ]

    return {
        "category_filter": category or "All",
        "total_products": total_products,
        "total_reviews": total_reviews,
        "analyzed_reviews": analyzed_count,
        "average_rating": avg_rating,
        "positive_count": pos,
        "neutral_count": neu,
        "negative_count": neg,
        "positive_pct": _percent(pos, analyzed_count),
        "neutral_pct": _percent(neu, analyzed_count),
        "negative_pct": _percent(neg, analyzed_count),
        "complaint_count": complaints,
        "complaint_pct": _percent(complaints, analyzed_count),
        "complaint_categories": _aggregate_complaints(analyses),
        "aspects": _aggregate_aspects(analyses),
        "topics": _aggregate_topics(analyses),
        "categories": categories_breakdown,
    }


def get_product_analytics(db: Session, product: Product) -> dict:
    """Compute aggregated analytics for one product from stored reviews and analysis."""
    reviews = db.query(Review).filter(Review.product_id == product.id).all()
    review_ids = [r.id for r in reviews]
    analyses = (
        db.query(ReviewAnalysis).filter(ReviewAnalysis.review_id.in_(review_ids)).all()
        if review_ids
        else []
    )

    total_reviews = len(reviews)
    avg_rating = round(sum(r.rating for r in reviews) / total_reviews, 2) if total_reviews else 0.0
    rating_dist = {str(star): sum(1 for r in reviews if r.rating == star) for star in range(1, 6)}

    analyzed_count = len(analyses)
    pos = sum(1 for a in analyses if a.sentiment == "Positive")
    neu = sum(1 for a in analyses if a.sentiment == "Neutral")
    neg = sum(1 for a in analyses if a.sentiment == "Negative")
    complaints = sum(1 for a in analyses if a.complaint_flag)

    return {
        "product_id": product.id,
        "parent_asin": product.parent_asin,
        "product_name": product.product_name,
        "product_category": product.product_category,
        "brand": product.brand,
        "price": product.price,
        "total_reviews": total_reviews,
        "analyzed_reviews": analyzed_count,
        "average_rating": avg_rating,
        "rating_distribution": rating_dist,
        "positive_count": pos,
        "neutral_count": neu,
        "negative_count": neg,
        "positive_pct": _percent(pos, analyzed_count),
        "neutral_pct": _percent(neu, analyzed_count),
        "negative_pct": _percent(neg, analyzed_count),
        "complaint_count": complaints,
        "complaint_pct": _percent(complaints, analyzed_count),
        "complaint_categories": _aggregate_complaints(analyses),
        "aspects": _aggregate_aspects(analyses),
        "topics": _aggregate_topics(analyses),
    }


def get_sample_complaints(db: Session, product_id: int, limit: int = 5) -> list[str]:
    """Fetch a few short complaint snippets to give Gemini real context."""
    rows = (
        db.query(ReviewAnalysis.complaint_text)
        .join(Review, ReviewAnalysis.review_id == Review.id)
        .filter(
            Review.product_id == product_id,
            ReviewAnalysis.complaint_flag.is_(True),
            ReviewAnalysis.complaint_text.isnot(None),
        )
        .limit(limit)
        .all()
    )
    return [r[0] for r in rows if r[0]]
