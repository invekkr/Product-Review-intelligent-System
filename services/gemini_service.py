"""Google Gemini API integration for contextual summaries and recommendations.

Uses the official `google-genai` Python SDK.
Important design rules:
- Never sends thousands of raw reviews to Gemini. Only aggregated metrics and a
  few short representative snippets are passed in the prompt.
- Caches responses in PostgreSQL (`ai_insights`) to avoid repeat API calls.
- Fails gracefully when GEMINI_API_KEY is missing or the API returns an error.
- Never fabricates Gemini responses.
"""

from datetime import datetime, timezone
import json
import os
import re

from dotenv import load_dotenv
from sqlalchemy.orm import Session

from database.models import AIInsightCache

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY is present."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "your_api_key_here"


def _extract_json_block(text: str) -> dict | None:
    """Parse JSON returned directly or wrapped inside markdown code fences."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _call_gemini(prompt: str) -> tuple[dict | None, str | None]:
    """Call Gemini using google-genai SDK and return (json_dict, error_message)."""
    if not is_gemini_configured():
        return None, (
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and set "
            "a valid Gemini API key from https://aistudio.google.com/apikey to enable AI insights."
        )

    try:
        from google import genai

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY").strip())
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            return None, "Gemini API returned an empty response."

        parsed = _extract_json_block(raw_text)
        if parsed is None:
            return {"raw_text": raw_text}, None
        return parsed, None
    except Exception as exc:
        err_msg = str(exc)
        if "429" in err_msg or "quota" in err_msg.lower() or "rate" in err_msg.lower():
            return None, "Gemini API rate limit or quota reached. Please try again later."
        return None, f"Gemini API request failed: {err_msg}"


def _get_cached(db: Session, cache_key: str) -> AIInsightCache | None:
    return db.query(AIInsightCache).filter(AIInsightCache.cache_key == cache_key).first()


def _save_cache(
    db: Session,
    cache_key: str,
    insight_type: str,
    content: dict,
    review_count: int,
    product_id: int | None = None,
) -> AIInsightCache:
    existing = _get_cached(db, cache_key)
    if existing:
        existing.content = content
        existing.model_name = GEMINI_MODEL
        existing.review_count_snapshot = review_count
        existing.created_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(existing)
        return existing

    entry = AIInsightCache(
        cache_key=cache_key,
        insight_type=insight_type,
        product_id=product_id,
        content=content,
        model_name=GEMINI_MODEL,
        review_count_snapshot=review_count,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def generate_product_summary(
    db: Session,
    product_id: int,
    analytics: dict,
    sample_complaints: list[str],
    force_refresh: bool = False,
) -> dict:
    """Generate or fetch a cached contextual review summary for one product."""
    cache_key = f"summary:{product_id}"
    if not force_refresh:
        cached = _get_cached(db, cache_key)
        if cached:
            return {
                "available": True,
                "cached": True,
                "model": cached.model_name,
                "generated_at": cached.created_at.isoformat(),
                "data": cached.content,
                "error": None,
            }

    prompt = f"""You are a helpful product analytics assistant.
Analyze the following AGGREGATED customer review metrics for one e-commerce product.
Return ONLY valid JSON with these keys:
- "overall_sentiment": short 1-2 sentence overview
- "praised_features": list of 2-4 concise strengths
- "common_complaints": list of 2-4 concise recurring issues (or note if rare)
- "product_weaknesses": list of 1-3 key weaknesses
- "key_observations": list of 2-3 objective observations

Product: {analytics['product_name']}
Category: {analytics['product_category']}
Total reviews analyzed: {analytics['total_reviews']}
Average star rating: {analytics['average_rating']}/5
Sentiment split: {analytics['positive_pct']}% positive, {analytics['neutral_pct']}% neutral, {analytics['negative_pct']}% negative
Total complaints detected: {analytics['complaint_count']}
Top complaint categories: {json.dumps(analytics.get('complaint_categories', [])[:6])}
Aspect sentiment breakdown: {json.dumps(analytics.get('aspects', [])[:8])}
Top recurring topics: {json.dumps(analytics.get('topics', [])[:8])}
Representative complaint snippets (max 5): {json.dumps(sample_complaints[:5])}
"""

    result, error = _call_gemini(prompt)
    if error:
        return {
            "available": False,
            "cached": False,
            "model": GEMINI_MODEL,
            "generated_at": None,
            "data": None,
            "error": error,
        }

    saved = _save_cache(db, cache_key, "summary", result, analytics["total_reviews"], product_id=product_id)
    return {
        "available": True,
        "cached": False,
        "model": saved.model_name,
        "generated_at": saved.created_at.isoformat(),
        "data": saved.content,
        "error": None,
    }


def generate_improvement_recommendations(
    db: Session,
    product_id: int,
    analytics: dict,
    sample_complaints: list[str],
    force_refresh: bool = False,
) -> dict:
    """Generate or fetch cached actionable improvement recommendations for one product."""
    cache_key = f"recommendations:{product_id}"
    if not force_refresh:
        cached = _get_cached(db, cache_key)
        if cached:
            return {
                "available": True,
                "cached": True,
                "model": cached.model_name,
                "generated_at": cached.created_at.isoformat(),
                "data": cached.content,
                "error": None,
            }

    prompt = f"""You are a product manager reviewing aggregated customer feedback.
Based ONLY on the data below, suggest practical product improvement actions.
Return ONLY valid JSON with this structure:
{{
  "recommendations": [
    {{
      "priority": "High" | "Medium" | "Low",
      "area": "short aspect/area name",
      "issue_summary": "what customers reported",
      "action": "concrete step to investigate or improve"
    }}
  ],
  "monitoring_note": "1 short sentence on what metric to watch next"
}}
Provide 3 to 5 recommendations ordered by priority.

Product: {analytics['product_name']}
Category: {analytics['product_category']}
Total reviews: {analytics['total_reviews']}, Avg rating: {analytics['average_rating']}/5
Sentiment: {analytics['positive_pct']}% positive, {analytics['neutral_pct']}% neutral, {analytics['negative_pct']}% negative
Complaints detected: {analytics['complaint_count']}
Complaint categories: {json.dumps(analytics.get('complaint_categories', [])[:6])}
Aspect sentiment: {json.dumps(analytics.get('aspects', [])[:8])}
Complaint snippets: {json.dumps(sample_complaints[:5])}
"""

    result, error = _call_gemini(prompt)
    if error:
        return {
            "available": False,
            "cached": False,
            "model": GEMINI_MODEL,
            "generated_at": None,
            "data": None,
            "error": error,
        }

    saved = _save_cache(
        db, cache_key, "recommendations", result, analytics["total_reviews"], product_id=product_id
    )
    return {
        "available": True,
        "cached": False,
        "model": saved.model_name,
        "generated_at": saved.created_at.isoformat(),
        "data": saved.content,
        "error": None,
    }


def generate_product_comparison(
    db: Session,
    product_analytics_list: list[dict],
    force_refresh: bool = False,
) -> dict:
    """Generate or fetch a cached Gemini comparison across two or more products."""
    ids_sorted = sorted(item["product_id"] for item in product_analytics_list)
    cache_key = "comparison:" + ",".join(str(i) for i in ids_sorted)
    total_reviews = sum(item["total_reviews"] for item in product_analytics_list)

    if not force_refresh:
        cached = _get_cached(db, cache_key)
        if cached:
            return {
                "available": True,
                "cached": True,
                "model": cached.model_name,
                "generated_at": cached.created_at.isoformat(),
                "data": cached.content,
                "error": None,
            }

    compact = [
        {
            "product_id": a["product_id"],
            "product_name": a["product_name"],
            "category": a["product_category"],
            "total_reviews": a["total_reviews"],
            "average_rating": a["average_rating"],
            "positive_pct": a["positive_pct"],
            "negative_pct": a["negative_pct"],
            "complaint_count": a["complaint_count"],
            "top_complaints": a.get("complaint_categories", [])[:4],
            "aspects": a.get("aspects", [])[:6],
        }
        for a in product_analytics_list
    ]

    prompt = f"""Compare these products using ONLY their aggregated review metrics.
Return ONLY valid JSON with these keys:
- "winner_summary": 1-2 sentence overview of which product leads on satisfaction and why
- "customer_satisfaction": short comparison note
- "strongest_aspects": dict mapping product_name -> list of top strengths
- "weakest_aspects": dict mapping product_name -> list of main weaknesses
- "common_complaints": short comparison of recurring complaints
- "overall_verdict": concise recommendation for shoppers and product teams

Products data:
{json.dumps(compact)}
"""

    result, error = _call_gemini(prompt)
    if error:
        return {
            "available": False,
            "cached": False,
            "model": GEMINI_MODEL,
            "generated_at": None,
            "data": None,
            "error": error,
        }

    saved = _save_cache(db, cache_key, "comparison", result, total_reviews, product_id=None)
    return {
        "available": True,
        "cached": False,
        "model": saved.model_name,
        "generated_at": saved.created_at.isoformat(),
        "data": saved.content,
        "error": None,
    }
