"""Ingest cleaned Amazon Reviews 2023 CSV into PostgreSQL without duplicates."""

from datetime import datetime
from pathlib import Path
import pandas as pd

from database.connection import SessionLocal
from database.init_db import init_db, make_review_hash
from database.models import Product, Review


CLEANED_CSV_PATH = Path("data/processed/reviews_cleaned.csv")


def _parse_date(value):
    if pd.isna(value) or str(value).strip() == "":
        return None
    try:
        return datetime.strptime(str(value).strip()[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _clean_float(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _clean_int(value):
    if pd.isna(value):
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def ingest_reviews(csv_path: Path = CLEANED_CSV_PATH, batch_size: int = 1000) -> dict:
    """Load cleaned CSV into products and reviews tables, skipping duplicates."""
    init_db()
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows from {csv_path}")

    db = SessionLocal()
    inserted_products = 0
    inserted_reviews = 0
    skipped_reviews = 0

    try:
        existing_products = {p.parent_asin: p for p in db.query(Product).all() if p.parent_asin}

        unique_products = df[
            ["parent_asin", "product_name", "product_category", "brand", "price"]
        ].drop_duplicates(subset=["parent_asin"])

        for _, row in unique_products.iterrows():
            parent_asin = str(row["parent_asin"]).strip()
            if parent_asin in existing_products:
                continue
            product = Product(
                parent_asin=parent_asin,
                product_name=str(row["product_name"]).strip()[:600],
                product_category=str(row["product_category"]).strip(),
                brand=("Unknown" if pd.isna(row.get("brand")) else str(row["brand"]).strip())[:200] or "Unknown",
                price=_clean_float(row.get("price")),
            )
            db.add(product)
            db.flush()
            existing_products[parent_asin] = product
            inserted_products += 1
        db.commit()

        existing_hashes = {h[0] for h in db.query(Review.review_hash).all()}
        batch = []

        for _, row in df.iterrows():
            parent_asin = str(row["parent_asin"]).strip()
            review_title = "" if pd.isna(row.get("review_title")) else str(row["review_title"]).strip()
            review_text = str(row["review_text"]).strip()
            user_id = None if pd.isna(row.get("user_id")) else str(row["user_id"]).strip()

            review_hash = make_review_hash(parent_asin, review_title, review_text, user_id)
            if review_hash in existing_hashes:
                skipped_reviews += 1
                continue

            existing_hashes.add(review_hash)
            product = existing_products[parent_asin]
            batch.append(
                Review(
                    product_id=product.id,
                    product_category=product.product_category,
                    asin=None if pd.isna(row.get("asin")) else str(row["asin"]).strip(),
                    review_title=review_title[:600],
                    review_text=review_text,
                    rating=int(row["rating"]),
                    review_date=_parse_date(row.get("review_date")),
                    timestamp_ms=_clean_int(row.get("timestamp_ms")),
                    user_id=user_id,
                    helpful_vote=int(row.get("helpful_vote") or 0),
                    verified_purchase=None if pd.isna(row.get("verified_purchase")) else bool(row["verified_purchase"]),
                    review_hash=review_hash,
                )
            )
            inserted_reviews += 1

            if len(batch) >= batch_size:
                db.bulk_save_objects(batch)
                db.commit()
                batch.clear()

        if batch:
            db.bulk_save_objects(batch)
            db.commit()

        summary = {
            "products_inserted": inserted_products,
            "reviews_inserted": inserted_reviews,
            "reviews_skipped": skipped_reviews,
            "total_products": db.query(Product).count(),
            "total_reviews": db.query(Review).count(),
        }
        print(f"Ingestion complete: {summary}")
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    ingest_reviews()
