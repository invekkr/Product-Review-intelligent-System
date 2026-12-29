"""Database table creation and simple CRUD helpers."""

from datetime import date
import hashlib
from sqlalchemy.orm import Session

from database.connection import Base, engine
from database.models import Product, Review


def init_db() -> None:
    """Create all tables in PostgreSQL if they do not exist yet."""
    Base.metadata.create_all(bind=engine)


def make_review_hash(
    product_key: str,
    review_title: str,
    review_text: str,
    user_id: str | None = None,
) -> str:
    """Generate a SHA-256 hash to prevent duplicate review ingestion."""
    parts = [
        str(product_key or "").strip().lower(),
        str(user_id or "").strip().lower(),
        str(review_title or "").strip().lower(),
        str(review_text or "").strip().lower(),
    ]
    return hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()


def get_or_create_product(
    db: Session,
    product_name: str,
    product_category: str = "Electronics",
    brand: str = "Unknown",
    parent_asin: str | None = None,
    price: float | None = None,
) -> Product:
    """Look up a product by parent_asin (when given) or name, creating it if missing."""
    if parent_asin:
        existing = db.query(Product).filter(Product.parent_asin == parent_asin).first()
        if existing:
            return existing

    clean_name = product_name.strip()[:600]
    existing = (
        db.query(Product)
        .filter(Product.product_name == clean_name, Product.product_category == product_category)
        .first()
    )
    if existing:
        return existing

    product = Product(
        parent_asin=parent_asin,
        product_name=clean_name,
        product_category=product_category.strip() or "Electronics",
        brand=(brand or "Unknown").strip()[:200] or "Unknown",
        price=price,
    )
    db.add(product)
    db.flush()
    return product


def insert_review(
    db: Session,
    product: Product,
    review_title: str,
    review_text: str,
    rating: int,
    review_date: date | None = None,
    asin: str | None = None,
    timestamp_ms: int | None = None,
    user_id: str | None = None,
    helpful_vote: int = 0,
    verified_purchase: bool | None = None,
) -> tuple[Review, bool]:
    """Insert a review if not already stored. Returns (review, created)."""
    product_key = product.parent_asin or product.product_name
    review_hash = make_review_hash(product_key, review_title, review_text, user_id)
    existing = db.query(Review).filter(Review.review_hash == review_hash).first()
    if existing:
        return existing, False

    review = Review(
        product_id=product.id,
        product_category=product.product_category,
        asin=asin,
        review_title=review_title.strip()[:600],
        review_text=review_text.strip(),
        rating=int(rating),
        review_date=review_date,
        timestamp_ms=timestamp_ms,
        user_id=user_id,
        helpful_vote=int(helpful_vote or 0),
        verified_purchase=verified_purchase,
        review_hash=review_hash,
    )
    db.add(review)
    db.flush()
    return review, True


if __name__ == "__main__":
    init_db()
    print("Database tables initialized successfully.")
