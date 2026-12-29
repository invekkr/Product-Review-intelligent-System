"""FastAPI REST API for the Product Review Intelligent System."""

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from database.connection import check_database_connection, get_db
from database.init_db import get_or_create_product, init_db, insert_review
from database.models import Product, Review, ReviewAnalysis
from nlp.pipeline import analyze_review
from schemas import ReviewAnalysisResponse, ReviewCreateRequest
from services.analytics import (
    get_overview_analytics,
    get_product_analytics,
    get_sample_complaints,
)
from services.gemini_service import (
    generate_improvement_recommendations,
    generate_product_comparison,
    generate_product_summary,
    is_gemini_configured,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Make sure tables exist whenever the API starts
    init_db()
    yield


app = FastAPI(
    title="Product Review Intelligent System API",
    description=(
        "REST API for multi-category Amazon Reviews 2023 analytics using "
        "PostgreSQL, NLTK VADER, category-aware aspect analysis, complaint detection, "
        "TF-IDF topics, and optional Google Gemini insights."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "application": "Product Review Intelligent System",
        "status": "running",
        "docs_url": "/docs",
        "gemini_configured": is_gemini_configured(),
    }


@app.get("/health")
def health(db: Session = Depends(get_db)):
    db_ok = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail="Database connection unavailable")
    return {
        "status": "healthy",
        "database": "connected",
        "total_products": db.query(Product).count(),
        "total_reviews": db.query(Review).count(),
        "gemini_configured": is_gemini_configured(),
    }


@app.get("/categories")
def list_categories(db: Session = Depends(get_db)):
    rows = (
        db.query(
            Product.product_category,
            func.count(func.distinct(Product.id)),
            func.count(Review.id),
            func.avg(Review.rating),
        )
        .outerjoin(Review, Review.product_id == Product.id)
        .group_by(Product.product_category)
        .order_by(func.count(Review.id).desc())
        .all()
    )
    return [
        {
            "category": cat,
            "product_count": int(p_cnt),
            "review_count": int(r_cnt),
            "avg_rating": round(float(avg_r), 2) if avg_r is not None else 0.0,
        }
        for cat, p_cnt, r_cnt, avg_r in rows
    ]


@app.get("/overview")
def overview(
    category: str | None = Query(default=None, description="Optional category filter"),
    db: Session = Depends(get_db),
):
    return get_overview_analytics(db, category=category)


@app.get("/products")
def list_products(
    category: str | None = Query(default=None),
    search: str | None = Query(default=None),
    min_reviews: int = Query(default=1, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    q = (
        db.query(
            Product,
            func.count(Review.id).label("review_count"),
            func.avg(Review.rating).label("avg_rating"),
        )
        .outerjoin(Review, Review.product_id == Product.id)
        .group_by(Product.id)
    )
    if category and category != "All":
        q = q.filter(Product.product_category == category)
    if search:
        like_term = f"%{search.strip()}%"
        q = q.filter(or_(Product.product_name.ilike(like_term), Product.brand.ilike(like_term)))
    if min_reviews > 0:
        q = q.having(func.count(Review.id) >= min_reviews)

    rows = q.order_by(func.count(Review.id).desc()).offset(offset).limit(limit).all()
    return [
        {
            "id": p.id,
            "parent_asin": p.parent_asin,
            "product_name": p.product_name,
            "product_category": p.product_category,
            "brand": p.brand,
            "price": p.price,
            "review_count": int(cnt),
            "avg_rating": round(float(avg_r), 2) if avg_r is not None else 0.0,
        }
        for p, cnt, avg_r in rows
    ]


@app.get("/products/{product_id}")
def get_product(product_id: int, db: Session = Depends(get_db)):
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    review_count = db.query(Review).filter(Review.product_id == product.id).count()
    avg_rating = db.query(func.avg(Review.rating)).filter(Review.product_id == product.id).scalar()
    return {
        "id": product.id,
        "parent_asin": product.parent_asin,
        "product_name": product.product_name,
        "product_category": product.product_category,
        "brand": product.brand,
        "price": product.price,
        "review_count": review_count,
        "avg_rating": round(float(avg_rating), 2) if avg_rating is not None else 0.0,
    }


@app.get("/products/{product_id}/reviews")
def get_product_reviews(
    product_id: int,
    sentiment: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")

    q = (
        db.query(Review, ReviewAnalysis)
        .outerjoin(ReviewAnalysis, ReviewAnalysis.review_id == Review.id)
        .filter(Review.product_id == product_id)
    )
    if sentiment and sentiment != "All":
        q = q.filter(ReviewAnalysis.sentiment == sentiment)

    total = q.count()
    rows = q.order_by(Review.id.desc()).offset((page - 1) * page_size).limit(page_size).all()
    items = []
    for rev, ana in rows:
        items.append(
            {
                "id": rev.id,
                "product_id": rev.product_id,
                "product_category": rev.product_category,
                "review_title": rev.review_title,
                "review_text": rev.review_text,
                "rating": rev.rating,
                "review_date": rev.review_date.isoformat() if rev.review_date else None,
                "helpful_vote": rev.helpful_vote,
                "verified_purchase": rev.verified_purchase,
                "sentiment": ana.sentiment if ana else None,
                "sentiment_score": ana.sentiment_score if ana else None,
                "extracted_aspects": ana.extracted_aspects if ana else [],
                "complaint_flag": ana.complaint_flag if ana else False,
                "complaint_category": ana.complaint_category if ana else None,
                "extracted_topics": ana.extracted_topics if ana else [],
            }
        )

    return {
        "product_id": product_id,
        "page": page,
        "page_size": page_size,
        "total": total,
        "items": items,
    }


@app.get("/reviews")
def search_reviews(
    category: str | None = Query(default=None),
    product_id: int | None = Query(default=None),
    sentiment: str | None = Query(default=None),
    complaint_only: bool = Query(default=False),
    search: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
):
    q = (
        db.query(Review, Product, ReviewAnalysis)
        .join(Product, Review.product_id == Product.id)
        .outerjoin(ReviewAnalysis, ReviewAnalysis.review_id == Review.id)
    )
    if category and category != "All":
        q = q.filter(Review.product_category == category)
    if product_id:
        q = q.filter(Review.product_id == product_id)
    if sentiment and sentiment != "All":
        q = q.filter(ReviewAnalysis.sentiment == sentiment)
    if complaint_only:
        q = q.filter(ReviewAnalysis.complaint_flag.is_(True))
    if search:
        term = f"%{search.strip()}%"
        q = q.filter(or_(Review.review_title.ilike(term), Review.review_text.ilike(term)))

    total = q.count()
    rows = q.order_by(Review.id.desc()).offset((page - 1) * page_size).limit(page_size).all()
    items = [
        {
            "id": rev.id,
            "product_id": prod.id,
            "product_name": prod.product_name,
            "product_category": rev.product_category,
            "review_title": rev.review_title,
            "review_text": rev.review_text,
            "rating": rev.rating,
            "review_date": rev.review_date.isoformat() if rev.review_date else None,
            "sentiment": ana.sentiment if ana else None,
            "sentiment_score": ana.sentiment_score if ana else None,
            "complaint_flag": ana.complaint_flag if ana else False,
            "complaint_category": ana.complaint_category if ana else None,
            "extracted_aspects": ana.extracted_aspects if ana else [],
            "extracted_topics": ana.extracted_topics if ana else [],
        }
        for rev, prod, ana in rows
    ]
    return {"page": page, "page_size": page_size, "total": total, "items": items}


@app.get("/products/{product_id}/analytics")
def product_analytics(product_id: int, db: Session = Depends(get_db)):
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    return get_product_analytics(db, product)


@app.get("/products/{product_id}/summary")
def product_summary(
    product_id: int,
    refresh: bool = Query(default=False, description="Force a new Gemini API call"),
    db: Session = Depends(get_db),
):
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    analytics = get_product_analytics(db, product)
    complaints = get_sample_complaints(db, product.id)
    return generate_product_summary(db, product.id, analytics, complaints, force_refresh=refresh)


@app.get("/products/{product_id}/recommendations")
def product_recommendations(
    product_id: int,
    refresh: bool = Query(default=False, description="Force a new Gemini API call"),
    db: Session = Depends(get_db),
):
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    analytics = get_product_analytics(db, product)
    complaints = get_sample_complaints(db, product.id)
    return generate_improvement_recommendations(
        db, product.id, analytics, complaints, force_refresh=refresh
    )


@app.get("/compare")
def compare_products(
    product_ids: str = Query(..., description="Comma-separated product IDs, e.g. 1,2"),
    include_ai: bool = Query(default=False, description="Include Gemini comparison if configured"),
    refresh: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    try:
        ids = [int(x.strip()) for x in product_ids.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="product_ids must be comma-separated integers")

    # Deduplicate while preserving order
    ids = list(dict.fromkeys(ids))
    if len(ids) < 2:
        raise HTTPException(status_code=400, detail="Provide at least 2 distinct product IDs to compare")

    products = db.query(Product).filter(Product.id.in_(ids)).all()
    if len(products) != len(ids):
        found = {p.id for p in products}
        missing = [i for i in ids if i not in found]
        raise HTTPException(status_code=404, detail=f"Products not found: {missing}")

    analytics_list = [get_product_analytics(db, p) for p in products]
    response = {"products": analytics_list, "ai_comparison": None}
    if include_ai:
        response["ai_comparison"] = generate_product_comparison(db, analytics_list, force_refresh=refresh)
    return response


@app.post("/reviews", response_model=ReviewAnalysisResponse, status_code=201)
def create_and_analyze_review(payload: ReviewCreateRequest, db: Session = Depends(get_db)):
    if payload.product_id is not None:
        product = db.query(Product).filter(Product.id == payload.product_id).first()
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
    elif payload.product_name:
        product = get_or_create_product(
            db,
            product_name=payload.product_name,
            product_category=payload.product_category,
            brand=payload.brand,
        )
    else:
        raise HTTPException(status_code=400, detail="Provide either product_id or product_name")

    review, created = insert_review(
        db=db,
        product=product,
        review_title=payload.review_title,
        review_text=payload.review_text,
        rating=payload.rating,
        review_date=payload.review_date,
        verified_purchase=payload.verified_purchase,
    )

    existing_analysis = (
        db.query(ReviewAnalysis).filter(ReviewAnalysis.review_id == review.id).first()
    )
    if existing_analysis and not created:
        db.commit()
        return ReviewAnalysisResponse(
            review_id=review.id,
            product_id=product.id,
            product_name=product.product_name,
            product_category=product.product_category,
            created=False,
            sentiment=existing_analysis.sentiment,
            sentiment_score=existing_analysis.sentiment_score,
            extracted_aspects=existing_analysis.extracted_aspects or [],
            complaint_flag=existing_analysis.complaint_flag,
            complaint_category=existing_analysis.complaint_category,
            complaint_text=existing_analysis.complaint_text,
            extracted_topics=existing_analysis.extracted_topics or [],
        )

    result = analyze_review(
        review_text=review.review_text,
        review_title=review.review_title,
        rating=review.rating,
        product_category=product.product_category,
    )
    analysis = ReviewAnalysis(
        review_id=review.id,
        sentiment=result["sentiment"],
        sentiment_score=result["sentiment_score"],
        extracted_aspects=result["extracted_aspects"],
        complaint_flag=result["complaint_flag"],
        complaint_category=result["complaint_category"],
        complaint_text=result["complaint_text"],
        extracted_topics=result["extracted_topics"],
    )
    db.add(analysis)
    db.commit()

    return ReviewAnalysisResponse(
        review_id=review.id,
        product_id=product.id,
        product_name=product.product_name,
        product_category=product.product_category,
        created=created,
        sentiment=analysis.sentiment,
        sentiment_score=analysis.sentiment_score,
        extracted_aspects=analysis.extracted_aspects,
        complaint_flag=analysis.complaint_flag,
        complaint_category=analysis.complaint_category,
        complaint_text=analysis.complaint_text,
        extracted_topics=analysis.extracted_topics,
    )
