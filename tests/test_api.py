"""Integration tests for FastAPI endpoints and Gemini graceful fallback."""

from fastapi.testclient import TestClient

from database.connection import SessionLocal
from database.models import Product, Review
from main import app
from services import gemini_service


client = TestClient(app)


def test_root_and_health():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "running"

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["database"] == "connected"
    assert body["total_reviews"] >= 25000
    assert body["total_products"] > 0


def test_categories_include_all_six():
    r = client.get("/categories")
    assert r.status_code == 200
    cats = {item["category"] for item in r.json()}
    expected = {
        "Electronics",
        "Clothing, Shoes and Jewelry",
        "Home and Kitchen",
        "Beauty and Personal Care",
        "Books",
        "Sports and Outdoors",
    }
    assert expected.issubset(cats)


def test_overview_and_category_filter():
    all_ov = client.get("/overview").json()
    assert all_ov["total_reviews"] >= 25000
    assert all_ov["analyzed_reviews"] > 0

    elec_ov = client.get("/overview", params={"category": "Electronics"}).json()
    assert elec_ov["category_filter"] == "Electronics"
    assert 0 < elec_ov["total_reviews"] < all_ov["total_reviews"]


def test_products_analytics_reviews_and_compare():
    prods = client.get("/products", params={"min_reviews": 5, "limit": 5}).json()
    assert len(prods) >= 2
    p1, p2 = prods[0]["id"], prods[1]["id"]

    p_detail = client.get(f"/products/{p1}")
    assert p_detail.status_code == 200

    p_revs = client.get(f"/products/{p1}/reviews", params={"page": 1, "page_size": 5})
    assert p_revs.status_code == 200
    assert len(p_revs.json()["items"]) <= 5

    ana = client.get(f"/products/{p1}/analytics")
    assert ana.status_code == 200
    body = ana.json()
    assert body["total_reviews"] >= 5
    assert "positive_pct" in body and "aspects" in body and "topics" in body

    cmp_res = client.get("/compare", params={"product_ids": f"{p1},{p2}"})
    assert cmp_res.status_code == 200
    assert len(cmp_res.json()["products"]) == 2

    bad_cmp = client.get("/compare", params={"product_ids": f"{p1}"})
    assert bad_cmp.status_code == 400

    not_found = client.get("/products/99999999")
    assert not_found.status_code == 404


def test_gemini_graceful_fallback_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gemini_service.is_gemini_configured() is False
    result, err = gemini_service._call_gemini("Test prompt")
    assert result is None
    assert "GEMINI_API_KEY" in err


def test_post_review_creates_analyzes_and_deduplicates():
    payload = {
        "product_name": "Pytest Integration Test Headphones",
        "product_category": "Electronics",
        "brand": "TestBrand",
        "review_title": "Great camera, weak battery",
        "review_text": "The camera quality is excellent, but the battery drains very quickly.",
        "rating": 3,
    }
    r1 = client.post("/reviews", json=payload)
    assert r1.status_code == 201
    data1 = r1.json()
    assert data1["created"] is True
    assert data1["complaint_flag"] is True

    # Submitting the exact same review should not create a duplicate row
    r2 = client.post("/reviews", json=payload)
    assert r2.status_code == 201
    data2 = r2.json()
    assert data2["created"] is False
    assert data2["review_id"] == data1["review_id"]

    # Clean up test product & review so real dataset counts stay accurate
    db = SessionLocal()
    try:
        prod = db.query(Product).filter(Product.product_name == "Pytest Integration Test Headphones").first()
        if prod:
            db.delete(prod)
            db.commit()
    finally:
        db.close()
