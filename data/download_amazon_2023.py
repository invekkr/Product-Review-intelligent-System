"""Stream a balanced multi-category sample from the official Amazon Reviews 2023 dataset.

Official source:
    McAuley Lab, UC San Diego — https://amazon-reviews-2023.github.io/
    Reviews:  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/<Category>.jsonl.gz
    Metadata: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_<Category>.jsonl.gz

This script uses HTTP Range requests and streaming gzip decompression so only a
small leading slice of each multi-GB category file is downloaded.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import zlib

import requests


BASE_REVIEW_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories"
BASE_META_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories"

CATEGORIES = {
    "Electronics": "Electronics",
    "Clothing_Shoes_and_Jewelry": "Clothing, Shoes and Jewelry",
    "Home_and_Kitchen": "Home and Kitchen",
    "Beauty_and_Personal_Care": "Beauty and Personal Care",
    "Books": "Books",
    "Sports_and_Outdoors": "Sports and Outdoors",
}

TARGET_REVIEWS_PER_CATEGORY = 5000
MAX_REVIEW_SLICE_MB = 30
MAX_META_SLICE_MB = 25
RAW_DIR = Path("data/raw")


def stream_jsonl_prefix(url: str, max_bytes: int, max_records: int | None = None, timeout: int = 30):
    """Download up to `max_bytes` from a .jsonl.gz URL and yield decoded JSON dicts."""
    headers = {"Range": f"bytes=0-{max_bytes - 1}"}
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buffer = ""
    yielded = 0

    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            try:
                decoded = decompressor.decompress(chunk).decode("utf-8", errors="ignore")
            except zlib.error:
                break
            buffer += decoded
            lines = buffer.split("\n")
            buffer = lines[-1]
            for line in lines[:-1]:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                    yielded += 1
                    if max_records and yielded >= max_records:
                        return
                except json.JSONDecodeError:
                    continue


def fetch_category_sample(category_key: str, display_name: str) -> dict:
    """Stream reviews + product metadata for one category and write raw JSONL."""
    t0 = time.time()
    review_url = f"{BASE_REVIEW_URL}/{category_key}.jsonl.gz"
    meta_url = f"{BASE_META_URL}/meta_{category_key}.jsonl.gz"

    print(f"\n[{display_name}] Streaming review slice (max {MAX_REVIEW_SLICE_MB} MB)...")
    by_parent = defaultdict(list)
    seen_keys = set()
    total_scanned = 0

    # For Books, individual reviews are longer, so allow slightly larger byte slice
    rev_max_bytes = (45 if category_key == "Books" else MAX_REVIEW_SLICE_MB) * 1024 * 1024
    max_scan = 120_000

    for rec in stream_jsonl_prefix(review_url, max_bytes=rev_max_bytes, max_records=max_scan):
        total_scanned += 1
        parent_asin = rec.get("parent_asin")
        user_id = rec.get("user_id")
        text = rec.get("text")
        if not parent_asin or not text:
            continue
        dedupe_key = (user_id, rec.get("asin"), rec.get("timestamp"))
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        by_parent[parent_asin].append(rec)

    print(
        f"[{display_name}] Scanned {total_scanned:,} reviews across "
        f"{len(by_parent):,} products ({time.time() - t0:.1f}s)"
    )

    # Focus metadata lookup on products that have at least 3 reviews in our slice
    candidate_asins = {asin for asin, recs in by_parent.items() if len(recs) >= 3}
    print(f"[{display_name}] Looking up titles for {len(candidate_asins):,} multi-review products...")

    meta_map = {}
    meta_max_bytes = MAX_META_SLICE_MB * 1024 * 1024
    meta_scanned = 0
    for meta in stream_jsonl_prefix(meta_url, max_bytes=meta_max_bytes, max_records=100_000):
        meta_scanned += 1
        p_asin = meta.get("parent_asin")
        if p_asin in candidate_asins and meta.get("title"):
            meta_map[p_asin] = {
                "product_title": str(meta.get("title", "")).strip(),
                "brand": str(meta.get("store") or "").strip(),
                "price": meta.get("price"),
                "main_category": meta.get("main_category"),
            }
            # Stop early if we already matched enough products to easily fill our target
            matched_reviews = sum(len(by_parent[a]) for a in meta_map)
            if matched_reviews >= TARGET_REVIEWS_PER_CATEGORY * 2 and len(meta_map) >= 120:
                break

    print(f"[{display_name}] Scanned {meta_scanned:,} metadata items, matched {len(meta_map):,} products")

    # Select genuine reviews, prioritizing products with BOTH high review volume AND real titles
    selected = []
    products_used = 0
    matched_sorted = sorted(
        meta_map.keys(),
        key=lambda a: len(by_parent[a]),
        reverse=True,
    )
    for asin in matched_sorted:
        if len(selected) >= TARGET_REVIEWS_PER_CATEGORY:
            break
        recs = by_parent[asin]
        take = recs[: TARGET_REVIEWS_PER_CATEGORY - len(selected)]
        meta_info = meta_map[asin]
        for r in take:
            selected.append(
                {
                    "product_category": display_name,
                    "source_category": category_key,
                    "parent_asin": asin,
                    "asin": r.get("asin"),
                    "product_title": meta_info["product_title"],
                    "brand": meta_info["brand"],
                    "price": meta_info["price"],
                    "rating": r.get("rating"),
                    "title": r.get("title"),
                    "text": r.get("text"),
                    "timestamp": r.get("timestamp"),
                    "user_id": r.get("user_id"),
                    "helpful_vote": r.get("helpful_vote", 0),
                    "verified_purchase": r.get("verified_purchase"),
                }
            )
        products_used += 1

    # Fallback: if matched-title products didn't reach target, fill from next most-reviewed products
    if len(selected) < TARGET_REVIEWS_PER_CATEGORY:
        fallback_sorted = sorted(
            (a for a in by_parent if a not in meta_map),
            key=lambda a: len(by_parent[a]),
            reverse=True,
        )
        for asin in fallback_sorted:
            if len(selected) >= TARGET_REVIEWS_PER_CATEGORY:
                break
            recs = by_parent[asin]
            take = recs[: TARGET_REVIEWS_PER_CATEGORY - len(selected)]
            for r in take:
                selected.append(
                    {
                        "product_category": display_name,
                        "source_category": category_key,
                        "parent_asin": asin,
                        "asin": r.get("asin"),
                        "product_title": f"{display_name} Product ({asin})",
                        "brand": "",
                        "price": None,
                        "rating": r.get("rating"),
                        "title": r.get("title"),
                        "text": r.get("text"),
                        "timestamp": r.get("timestamp"),
                        "user_id": r.get("user_id"),
                        "helpful_vote": r.get("helpful_vote", 0),
                        "verified_purchase": r.get("verified_purchase"),
                    }
                )
            products_used += 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{category_key}_raw.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    rating_counts = dict(sorted(Counter(r["rating"] for r in selected).items()))
    with_real_title = sum(1 for r in selected if r["parent_asin"] in meta_map)
    elapsed = time.time() - t0
    stats = {
        "category": display_name,
        "file": str(out_path),
        "reviews_saved": len(selected),
        "products_used": products_used,
        "reviews_with_meta_title": with_real_title,
        "ratings": rating_counts,
        "elapsed_sec": round(elapsed, 1),
    }
    print(f"[{display_name}] Saved {len(selected):,} reviews ({products_used} products, {with_real_title:,} with metadata title) in {elapsed:.1f}s")
    return stats


def main():
    summary = []
    for key, display in CATEGORIES.items():
        summary.append(fetch_category_sample(key, display))

    total = sum(s["reviews_saved"] for s in summary)
    print("\n=== DOWNLOAD SUMMARY ===")
    for s in summary:
        print(
            f"  {s['category']:<30} {s['reviews_saved']:>5,} reviews | "
            f"{s['products_used']:>4} products | "
            f"{s['reviews_with_meta_title']:>5,} with real title | "
            f"ratings={s['ratings']}"
        )
    print(f"TOTAL RAW REVIEWS COLLECTED: {total:,}")


if __name__ == "__main__":
    main()
