"""Clean the raw Datafiniti Amazon Consumer Reviews dataset.

Source:
    Datafiniti Consumer Reviews of Amazon Products (1429_1.csv)
    Kaggle: https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products
    Mirror used for automated download:
    https://raw.githubusercontent.com/Arjun-Mota/amazon-product-reviews-sentiment-analysis/master/1429_1.csv
"""

from pathlib import Path
import pandas as pd


RAW_PATH = Path("data/raw/1429_1.csv")
PROCESSED_PATH = Path("data/processed/reviews_cleaned.csv")


def clean_product_name(raw_name: str) -> str:
    """Keep the first line of duplicated product names and trim trailing commas."""
    first_line = str(raw_name).split("\n")[0].strip()
    return first_line.strip(", ").strip()


def simplify_category(product_name: str, raw_categories: str) -> str:
    """Map noisy comma-separated categories into one clean product category."""
    name_lower = str(product_name).lower()
    cat_lower = str(raw_categories).lower()

    if "charger" in name_lower or "adapter" in name_lower or "cable" in name_lower or "case" in name_lower and "tablet" not in name_lower:
        return "Accessories"
    if "paperwhite" in name_lower or "voyage" in name_lower or "e-reader" in name_lower or "ereader" in name_lower or ("kindle" in name_lower and "fire" not in name_lower):
        return "E-Readers"
    if "echo" in name_lower or "tap" in name_lower or "speaker" in name_lower or "alexa" in name_lower:
        return "Smart Speakers"
    if "fire tv" in name_lower or "streaming" in cat_lower:
        return "Streaming Devices"
    if "tablet" in name_lower or "fire" in name_lower or "tablet" in cat_lower:
        return "Tablets"
    return "Electronics"


def load_and_clean_dataset(raw_path: Path = RAW_PATH, output_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Load the raw CSV, clean missing/invalid values, and write the processed CSV."""
    df = pd.read_csv(raw_path, low_memory=False)
    print(f"Loaded raw dataset: {len(df):,} rows, {df.shape[1]} columns")

    # Fill missing product names where another row shares the exact same product id
    id_to_name = df.dropna(subset=["name"]).groupby("id")["name"].first().to_dict()
    df["name"] = df["name"].fillna(df["id"].map(id_to_name))

    # Drop rows missing essential fields required for review analysis
    before_drop = len(df)
    df = df.dropna(subset=["name", "reviews.text", "reviews.rating"]).copy()
    print(f"Dropped {before_drop - len(df):,} rows missing name, review text, or rating")

    # Clean text fields
    df["product_id_source"] = df["id"].astype(str).str.strip()
    df["product_name"] = df["name"].apply(clean_product_name)
    df["brand"] = df["brand"].fillna("Amazon").astype(str).str.strip()
    df["product_category"] = [
        simplify_category(name, cats)
        for name, cats in zip(df["product_name"], df["categories"].fillna(""))
    ]
    df["review_title"] = df["reviews.title"].fillna("").astype(str).str.strip()
    df["review_text"] = df["reviews.text"].astype(str).str.strip()

    # Validate ratings as integers in 1..5
    df["rating"] = pd.to_numeric(df["reviews.rating"], errors="coerce")
    invalid_ratings = (~df["rating"].between(1, 5)).sum()
    df = df[df["rating"].between(1, 5)].copy()
    df["rating"] = df["rating"].astype(int)
    if invalid_ratings:
        print(f"Removed {invalid_ratings:,} rows with invalid ratings")

    # Parse review dates (invalid dates become NaT rather than dropping valid text)
    df["review_date"] = pd.to_datetime(df["reviews.date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")

    # Remove empty or extremely short reviews (< 10 chars)
    before_short = len(df)
    df = df[df["review_text"].str.len() >= 10].copy()
    print(f"Removed {before_short - len(df):,} very short reviews (< 10 characters)")

    # Remove duplicate reviews for the same product
    before_dupes = len(df)
    df = df.drop_duplicates(subset=["product_name", "review_title", "review_text"]).copy()
    print(f"Removed {before_dupes - len(df):,} duplicate reviews")

    # Derive a simple rating-based sentiment label only for comparison/EDA
    def rating_label(score: int) -> str:
        if score >= 4:
            return "Positive"
        if score == 3:
            return "Neutral"
        return "Negative"

    df["rating_sentiment"] = df["rating"].apply(rating_label)
    df["review_length"] = df["review_text"].str.len()
    df["word_count"] = df["review_text"].str.split().str.len()

    # Keep only the columns we need downstream
    keep_cols = [
        "product_id_source",
        "product_name",
        "brand",
        "product_category",
        "review_title",
        "review_text",
        "rating",
        "review_date",
        "rating_sentiment",
        "review_length",
        "word_count",
    ]
    cleaned = df[keep_cols].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset: {len(cleaned):,} rows -> {output_path}")
    print(f"Unique products: {cleaned['product_name'].nunique()}")
    print("Categories:", cleaned["product_category"].value_counts().to_dict())
    print("Ratings:", cleaned["rating"].value_counts().sort_index().to_dict())
    return cleaned


if __name__ == "__main__":
    load_and_clean_dataset()
