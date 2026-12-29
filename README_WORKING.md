# How the Product Review Intelligent System Works

This document explains how every part of the application operates and communicates end to end.

## 1. Overall Architecture

1. **Data Collection (`data/download_amazon_2023.py`)** streams 5,000 genuine reviews per category from the official **McAuley Lab Amazon Reviews 2023** `.jsonl.gz` files (6 categories = 30,000 raw reviews) and enriches popular products with real metadata (`title`, `brand`, `price`).
2. **Data Cleaning (`data/prepare_data.py`)** decodes HTML entities, removes tags, validates star ratings (`1..5`), converts millisecond timestamps to dates, drops reviews shorter than 10 characters, removes duplicates, and saves `data/processed/reviews_cleaned.csv` (28,960 rows).
3. **PostgreSQL Storage (`database/`)** stores normalized products, reviews, NLP analysis results, and cached Gemini insights.
4. **NLP Pipeline (`nlp/`)** analyzes actual review text locally using NLTK VADER, category-aware aspect dictionaries, negation-safe complaint rules, and TF-IDF topic grouping.
5. **FastAPI Backend (`main.py`)** exposes REST endpoints for analytics, search, comparison, new review ingestion, and optional Gemini AI calls.
6. **Google Gemini Layer (`services/gemini_service.py`)** receives only compact aggregated metrics and up to 5 complaint snippets to generate contextual summaries, recommendations, and comparisons. Responses are cached in PostgreSQL.
7. **Streamlit Dashboard (`dashboard/app.py`)** calls the FastAPI REST API and renders interactive Plotly visualizations across all 6 categories.

---

## 2. Database Structure

| Table | Purpose | Key Columns |
|---|---|---|
| `products` | Unique product catalog | `id`, `parent_asin` (unique), `product_name`, `product_category`, `brand`, `price` |
| `reviews` | Cleaned customer reviews | `id`, `product_id` (FK), `product_category`, `asin`, `review_title`, `review_text`, `rating`, `review_date`, `timestamp_ms`, `user_id`, `helpful_vote`, `verified_purchase`, `review_hash` (unique) |
| `review_analysis` | One-to-one NLP output per review | `id`, `review_id` (unique FK), `sentiment`, `sentiment_score`, `extracted_aspects` (JSON), `complaint_flag`, `complaint_category`, `complaint_text`, `extracted_topics` (JSON) |
| `ai_insights` | Cached Gemini responses | `id`, `cache_key` (unique), `insight_type`, `product_id`, `content` (JSON), `model_name`, `review_count_snapshot` |

**Duplicate prevention:** Every review receives a deterministic SHA-256 `review_hash` computed from `(product_key, user_id, review_title, review_text)`. Re-running `python -m database.ingest` or submitting the same review via `POST /reviews` skips creating duplicate rows.

**SQLAlchemy driver note:** `database/connection.py` automatically normalizes bare `postgresql://` URLs to `postgresql+psycopg2://` so standard `.env` connection strings work seamlessly with `psycopg2-binary` on SQLAlchemy 2.1.

---

## 3. NLP Processing Flow

### Step A — Preprocessing (`nlp/preprocessing.py`)
- Unescapes HTML entities and strips tags like `<br />`.
- Removes URLs and noisy symbols while **keeping punctuation and casing** for VADER (`keep_case=True`).
- Preserves negation words (`no`, `not`, `never`, `don't`, `but`, `however`, etc.) during tokenization so sentiment polarity is not inverted.

### Step B — Sentiment Classification (`nlp/sentiment.py`)
- Concatenates `review_title` and `review_text` and scores with NLTK VADER.
- Maps compound score to:
  - `Positive` (`>= 0.05`)
  - `Neutral` (`-0.05 < score < 0.05`)
  - `Negative` (`<= -0.05`)
- Star ratings are **not** copied as sentiment labels; they stay separate for comparison.

### Step C — Category-Aware Aspect Analysis (`nlp/aspect_analysis.py`)
1. Selects aspect keyword lists matching the product's `product_category` (all 6 categories have tailored dictionaries).
2. Splits reviews into sentences and further splits on contrast words (`but`, `however`, `although`, `though`, `except`, `yet`).
3. Matches aspect keywords as whole words/phrases.
4. Scores each aspect clause with VADER plus lightweight domain adjustments (e.g., `"runs small"`, `"battery drains"`, `"fits great"`, `"page turner"`).
5. Aggregates average aspect score and sentiment per review.

### Step D — Complaint Detection (`nlp/complaint_detection.py`)
- Checks each sentence against ordered complaint rule categories (`Battery / Charging Issue`, `Defective / Not Working`, `Damaged / Packaging Issue`, `Missing Parts / Wrong Item`, `Sizing / Fit Issue`, `Scent / Irritation / Quality Issue`, `Delivery / Shipping Issue`, `Customer Service / Refund`, `Poor Quality / Durability`, `Content / Print Issue`).
- Strips negated phrases like `"no issues"`, `"never had damage"`, or `"zero complaints"` before matching to reduce false positives.
- Falls back to `General Dissatisfaction` when a review has both a low rating (`<= 2`) and `Negative` sentiment.

### Step E — Topic Extraction (`nlp/topic_extraction.py`)
- `extract_review_topics()` maps cleaned tokens into readable domain topics (e.g., `Battery & Charging`, `Fit & Sizing`, `Scent & Skincare`, `Book Story & Reading`, `Outdoor & Workout Gear`).
- `extract_corpus_tfidf_terms()` runs Scikit-learn `TfidfVectorizer` (unigrams and bigrams) for corpus-level keyword discovery.

---

## 4. Gemini Request & Cache Flow

1. User clicks **Generate / Refresh AI Summary** in Streamlit (or calls `GET /products/{id}/summary`).
2. `services/gemini_service.py` checks `ai_insights` for `summary:{product_id}`.
3. On cache hit (when `refresh=false`), it immediately returns the stored JSON without calling Gemini.
4. On cache miss (or `refresh=true`):
   - `services/analytics.py` computes compact aggregated metrics from PostgreSQL.
   - Up to 5 short complaint snippets are fetched.
   - Only that compact JSON summary is sent to Gemini (`google-genai` SDK).
   - Valid JSON output is parsed, stored in `ai_insights`, and returned.
5. If `GEMINI_API_KEY` is missing, rate-limited, or errors, the endpoint returns `available: false` with a clear message and never fabricates output.

---

## 5. Example API Requests & Responses

### Check health
```bash
curl http://127.0.0.1:8000/health
```
```json
{
  "status": "healthy",
  "database": "connected",
  "total_products": 3012,
  "total_reviews": 28960,
  "gemini_configured": false
}
```

### Submit & analyze a new review
```bash
curl -X POST http://127.0.0.1:8000/reviews \
  -H "Content-Type: application/json" \
  -d '{
    "product_name": "Sample Wireless Headphones",
    "product_category": "Electronics",
    "review_title": "Great camera, weak battery",
    "review_text": "The camera quality is excellent, but the battery drains very quickly.",
    "rating": 3
  }'
```

### Compare two products
```bash
curl "http://127.0.0.1:8000/compare?product_ids=1,2&include_ai=false"
```

---

## 6. Docker Architecture

`docker-compose.yml` orchestrates three containers on a shared bridge network:
- **`db` (`postgres:15-alpine`)** with named volume `pgdata` and `pg_isready` healthcheck
- **`api`** running `uvicorn main:app --host 0.0.0.0 --port 8000`, connecting to `db:5432`
- **`dashboard`** running `streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0`, calling `http://api:8000`

---

## 7. Troubleshooting

- **`Cannot reach FastAPI backend`**: Verify `uvicorn main:app --reload` is running on port `8000` and matches `API_BASE_URL`.
- **`Database connection unavailable`**: Confirm PostgreSQL is running and `DATABASE_URL` in `.env` uses the right port/credentials.
- **`Resource 'vader_lexicon' not found`**: Run `python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords')"`.
- **`GEMINI_API_KEY is not configured`**: Copy `.env.example` to `.env`, add a valid key from Google AI Studio, and restart FastAPI.
