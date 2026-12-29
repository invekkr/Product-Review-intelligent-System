"""Clean the sampled Amazon Reviews 2023 raw JSONL files into a single CSV.

Source:
    McAuley Lab, UC San Diego — https://amazon-reviews-2023.github.io/
    Raw category files are stored unchanged in data/raw/*_raw.jsonl.
    Cleaned output is written to data/processed/reviews_cleaned.csv.
"""

from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re

import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/reviews_cleaned.csv")

EXPECTED_CATEGORIES = [
    "Electronics",
    "Clothing_Shoes_and_Jewelry",
    "Home_and_Kitchen",
    "Beauty_and_Personal_Care",
    "Books",
    "Sports_and_Outdoors",
]


def clean_html_and_space(text: str) -> str:
    """Decode HTML entities, strip tags like <br />, and collapse whitespace."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = html.unescape(str(text))
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_price(value) -> float | None:
    """Convert raw metadata price strings/numbers to float when valid."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = str(value).strip().replace("$", "").replace(",", "")
    try:
        num = float(text)
        return num if num >= 0 else None
    except ValueError:
        return None


def timestamp_ms_to_date(ts) -> str | None:
    """Convert epoch milliseconds from Amazon Reviews 2023 to YYYY-MM-DD."""
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return None
    try:
        dt = datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")
    except (ValueError, OSError, OverflowError):
        return None


def load_raw_records(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read all *_raw.jsonl files in data/raw/ into one DataFrame."""
    records = []
    files = sorted(raw_dir.glob("*_raw.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"No *_raw.jsonl files found in {raw_dir}. Run data/download_amazon_2023.py first."
        )

    for path in files:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        print(f"Loaded raw file: {path.name}")

    return pd.DataFrame(records)


def load_and_clean_dataset(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_PATH,
) -> pd.DataFrame:
    """Clean raw Amazon Reviews 2023 records and save data/processed/reviews_cleaned.csv."""
    df = load_raw_records(raw_dir)
    print(f"Total raw rows loaded: {len(df):,} across {df['product_category'].nunique()} categories")

    # Drop rows missing required review or product identifiers
    before_drop = len(df)
    df = df.dropna(subset=["parent_asin", "product_category", "text", "rating"]).copy()
    print(f"Dropped {before_drop - len(df):,} rows missing parent_asin, category, text, or rating")

    # Clean text columns
    df["product_name"] = df["product_title"].fillna("").apply(clean_html_and_space)
    missing_title = df["product_name"] == ""
    df.loc[missing_title, "product_name"] = (
        df.loc[missing_title, "product_category"] + " Product (" + df.loc[missing_title, "parent_asin"].astype(str) + ")"
    )
    df["brand"] = df["brand"].fillna("Unknown").apply(clean_html_and_space)
    df.loc[df["brand"] == "", "brand"] = "Unknown"
    df["price"] = df["price"].apply(parse_price)

    df["review_title"] = df["title"].fillna("").apply(clean_html_and_space)
    df["review_text"] = df["text"].fillna("").apply(clean_html_and_space)

    # Validate ratings as integers 1..5
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    invalid_ratings = int((~df["rating"].between(1, 5)).sum())
    df = df[df["rating"].between(1, 5)].copy()
    df["rating"] = df["rating"].astype(int)
    if invalid_ratings:
        print(f"Removed {invalid_ratings:,} rows with invalid ratings")

    # Convert epoch milliseconds to readable date
    df["timestamp_ms"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("Int64")
    df["review_date"] = df["timestamp_ms"].apply(timestamp_ms_to_date)

    df["helpful_vote"] = pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0).astype(int)
    df["verified_purchase"] = df["verified_purchase"].fillna(False).astype(bool)

    # Remove empty or very short reviews (< 10 chars)
    before_short = len(df)
    df = df[df["review_text"].str.len() >= 10].copy()
    print(f"Removed {before_short - len(df):,} very short reviews (< 10 characters)")

    # Remove duplicate reviews within the same product and category
    before_dupes = len(df)
    df = df.drop_duplicates(subset=["product_category", "parent_asin", "user_id", "review_title", "review_text"]).copy()
    print(f"Removed {before_dupes - len(df):,} duplicate reviews")

    # Add simple derived columns for EDA comparison
    def rating_label(score: int) -> str:
        if score >= 4:
            return "Positive"
        if score == 3:
            return "Neutral"
        return "Negative"

    df["rating_sentiment"] = df["rating"].apply(rating_label)
    df["review_length"] = df["review_text"].str.len()
    df["word_count"] = df["review_text"].str.split().str.len()

    keep_cols = [
        "product_category",
        "source_category",
        "parent_asin",
        "asin",
        "product_name",
        "brand",
        "price",
        "review_title",
        "review_text",
        "rating",
        "review_date",
        "timestamp_ms",
        "user_id",
        "helpful_vote",
        "verified_purchase",
        "rating_sentiment",
        "review_length",
        "word_count",
    ]
    cleaned = df[keep_cols].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    print(f"\nSaved cleaned dataset: {len(cleaned):,} rows -> {output_path}")
    print(f"Unique products (parent_asin): {cleaned['parent_asin'].nunique():,}")
    print("\nReviews per category:")
    for cat, count in cleaned["product_category"].value_counts().items():
        n_prod = cleaned.loc[cleaned["product_category"] == cat, "parent_asin"].nunique()
        print(f"  {cat:<30} {count:>6,} reviews across {n_prod:>4} products")
    print("\nRating distribution:", cleaned["rating"].value_counts().sort_index().to_dict())
    return cleaned


if __name__ == "__main__":
    load_and_clean_dataset()
