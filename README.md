# Product Review Intelligent System

A multi-category e-commerce review analytics platform that processes real Amazon product reviews using **PostgreSQL**, **NLTK VADER**, **category-aware NLP**, **FastAPI**, optional **Google Gemini API**, **Streamlit**, and **Docker Compose**.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![NLTK](https://img.shields.io/badge/NLP-NLTK_VADER-150458?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.10-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Gemini API](https://img.shields.io/badge/Google_Gemini-google--genai-4285F4?style=flat-square&logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)

---

## Project Walkthrough

[![Watch Project Walkthrough](demo/demo-thumbnail.png)](demo/product-review-intelligent-system-walkthrough.mp4)

> Click the thumbnail above to watch the **5:41** narrated **1080p HD** technical walkthrough (`13.96 MB` H.264 MP4 with neural voiceover and burned-in captions) covering system architecture, the 6-category Amazon Reviews 2023 dataset & PostgreSQL schema, category-aware NLP code walkthrough with live execution, **live `gemini-3.5-flash-lite` API insights & caching**, **live interactive FastAPI Swagger UI (`GET /health`, `GET /categories`, `POST /reviews`)**, **live Streamlit dashboard navigation across categories**, Docker Compose, and `pytest` results.

- Full narration script: [demo/walkthrough_script.md](demo/walkthrough_script.md)

---

## Project Overview

E-commerce catalogs accumulate thousands of reviews across very different product categories. Reading them manually makes it difficult to spot recurring defects, understand what buyers praise or criticize, or compare competing items objectively.

This system ingests **28,960 cleaned real-world reviews** from the official **Amazon Reviews 2023** dataset across **six distinct categories** and **3,012 products**. Routine text analysis runs locally using classic NLP techniques for speed and transparency, while the **Google Gemini API** is used strictly as an optional enhancement layer on aggregated statistics to produce contextual summaries, improvement recommendations, and product comparisons.

**Who benefits:**
- **Product managers & brand teams** monitoring recurring defects and category-specific weaknesses.
- **E-commerce analysts** comparing sentiment, ratings, and complaint frequency across products.
- **Developers & learners** exploring a practical, non-overengineered backend + NLP + LLM architecture.

---

## Project Demo

![Product Review Intelligent System — Streamlit Overview](screenshots/03_streamlit_overview.png)

> Live Streamlit dashboard connected directly to FastAPI and PostgreSQL 15, displaying KPIs, VADER text sentiment, and category breakdown across **3,012 products** and **28,960 reviews**.

---

## Key Features

- **Multi-category review analytics:** Balanced sample across six Amazon Reviews 2023 categories.
- **Text-based sentiment classification:** NLTK VADER scores review title and text directly (`Positive`, `Neutral`, `Negative`) rather than copying star ratings.
- **Category-aware aspect sentiment:** Tailored aspect keyword maps for each category (e.g., *Battery/Camera* for Electronics, *Fit & Size/Material* for Clothing, *Scent/Skin Compatibility* for Beauty, *Story & Plot/Pacing* for Books).
- **Negation-safe complaint detection:** Rule-based detector across 10 complaint categories with checks that avoid flagging phrases like *"no issues"* or *"no damage"*.
- **Recurring topic extraction:** Keyword-grouped domain topics per review plus Scikit-learn TF-IDF unigram/bigram corpus scoring.
- **Product-level analytics & comparison:** Per-product rating distribution, sentiment split, aspects, complaints, topics, and side-by-side multi-product comparison.
- **Optional Gemini AI insights:** Contextual review summaries, prioritized improvement recommendations, and AI comparisons cached in PostgreSQL (`ai_insights`), with graceful fallback when no API key is configured.
- **Interactive Streamlit dashboard:** Five views (*Overview*, *Product Deep Dive*, *Product Comparison*, *Review Explorer*, *Analyze New Review*).
- **REST API with Swagger UI:** Full FastAPI backend with Pydantic validation, SHA-256 deduplication, pagination, filtering, and live `POST /reviews` analysis.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Backend | FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL 15, SQLAlchemy 2.x, `psycopg2-binary` |
| NLP & Machine Learning | NLTK (VADER, stopwords), Scikit-learn (`TfidfVectorizer`), Pandas, NumPy |
| Generative AI | Google Gemini API (`google-genai` SDK, optional & cached) |
| Dashboard & Visualization | Streamlit, Plotly, Matplotlib, Seaborn |
| Deployment & Dev Tools | Docker, Docker Compose, Jupyter, Pytest, HTTPX TestClient, Git |

---

## System Architecture

```mermaid
flowchart TD
    A["Amazon Reviews 2023<br/>(6 Official Category Streams)"] --> B["Data Cleaning & Normalization<br/>(data/prepare_data.py)"]
    B --> C["PostgreSQL 15 Database<br/>(products, reviews, review_analysis, ai_insights)"]
    C --> D["Category-Aware NLP Pipeline<br/>(VADER, Aspects, Complaints, TF-IDF Topics)"]
    D --> C
    C --> E["FastAPI Backend<br/>(main.py + services/analytics.py)"]
    E --> F["Aggregated Metrics & Snippets<br/>(Python Aggregation)"]
    F --> G["Google Gemini API<br/>(Optional Cached Summaries & Recommendations)"]
    G --> C
    E --> H["Streamlit + Plotly Dashboard<br/>(dashboard/app.py)"]
    G --> H
```

Routine review scoring never calls an LLM. Only compact aggregated metrics and up to five short complaint snippets are passed to Gemini when requested, and results are cached in `ai_insights` to avoid repeat API usage.

---

## Dataset

- **Source:** [Amazon Reviews 2023 by McAuley Lab (UC San Diego)](https://amazon-reviews-2023.github.io/)
- **Collection method:** [`data/download_amazon_2023.py`](data/download_amazon_2023.py) streams the leading slice of each official category `.jsonl.gz` review and metadata file using HTTP Range requests and incremental gzip decompression — avoiding full multi-gigabyte downloads.
- **Fields preserved:** `product_category`, `source_category`, `parent_asin`, `asin`, `product_name`, `brand`, `price`, `review_title`, `review_text`, `rating`, `review_date`, `timestamp_ms`, `user_id`, `helpful_vote`, `verified_purchase`.
- **Preprocessing steps ([`data/prepare_data.py`](data/prepare_data.py)):** HTML entity decoding and tag stripping, star-rating validation (`1..5`), epoch millisecond → `YYYY-MM-DD` date conversion, removal of **1,017** very short reviews (`< 10` characters), and removal of **23** duplicates.

### Actual Processed Counts

| Category | Raw Reviews | Cleaned Reviews | Unique Products | Raw Metadata Titles | Avg Rating | 1–2★ Share |
|---|---:|---:|---:|---:|---:|---:|
| Beauty and Personal Care | 5,000 | 4,860 | 390 | 5,000 | 4.26 | 11.1% |
| Books | 5,000 | 4,836 | 551 | 157 | 4.43 | 7.0% |
| Sports and Outdoors | 5,000 | 4,824 | 447 | 5,000 | 4.46 | 8.1% |
| Clothing, Shoes and Jewelry | 5,000 | 4,822 | 571 | 5,000 | 4.34 | 9.7% |
| Home and Kitchen | 5,000 | 4,813 | 509 | 2,807 | 4.37 | 10.1% |
| Electronics | 5,000 | 4,805 | 544 | 4,251 | 4.35 | 10.9% |
| **Total** | **30,000** | **28,960** | **3,012** | **22,215** | **4.37** | **9.5%** |

*Metadata note:* In the `Books` category, 157 raw reviews matched titles inside the 25 MB metadata prefix; unmatched Books products display `Books Product (<parent_asin>)` with genuine review text and metadata retained.

![Cleaned dataset sample](screenshots/01_dataset_preview.png)

![Category distribution and negative rating share](screenshots/category_distribution.png)

![Star rating distribution overall and by category](screenshots/02_rating_distribution.png)

Full exploratory data analysis is available in [notebooks/review_analysis.ipynb](notebooks/review_analysis.ipynb).

---

## Application Screenshots

All images below are genuine captures from the running FastAPI and Streamlit applications backed by PostgreSQL 15.

### 1. Overview & Sentiment Analysis
![Main dashboard overview](screenshots/03_streamlit_overview.png)
*Main dashboard displaying KPIs, VADER sentiment distribution (`86.4%` positive, `4.34%` neutral, `9.3%` negative), and category review volume.*

### 2. Aspect-Based Sentiment, Complaint Detection & Topics
![Aspects, complaints, and recurring topics](screenshots/10_aspects_complaints_topics.png)
*Cross-category aspect sentiment breakdown, top complaint categories (`3,095` complaints flagged), and recurring discussion topics.*

### 3. Category-Aware Aspect Analysis
| Electronics Aspects | Beauty & Personal Care Aspects |
|---|---|
| ![Electronics aspects](screenshots/06_electronics_aspects.png) | ![Beauty aspects](screenshots/07_beauty_aspects.png) |
| *Build Quality, Price/Value, Sound Quality, Connectivity, Battery, Camera, and Display.* | *Skin & Hair Compatibility, Ingredients, Scent & Fragrance, Effectiveness, Texture, and Packaging.* |

### 4. Product Deep Dive & Product Comparison
| Product Deep Dive | Product Comparison |
|---|---|
| ![Product deep dive](screenshots/04_product_deep_dive.png) | ![Product comparison](screenshots/11_product_comparison.png) |
| *Individual product metrics, star rating histogram, and sentiment split.* | *Side-by-side comparison across ratings, sentiment percentages, and complaint counts.* |

### 5. Review Explorer & Gemini Insights Panel
| Review Explorer | Live Gemini AI Insights (`gemini-3.5-flash-lite`) |
|---|---|
| ![Review explorer](screenshots/05_review_explorer.png) | ![Gemini insights panel](screenshots/gemini_insights_panel.png) |
| *Filter reviews by category, keyword, sentiment, and complaint status.* | *Live cached Gemini review summary rendered in Streamlit with `overall_sentiment`, `praised_features`, `common_complaints`, `product_weaknesses`, and `key_observations`.* |

### 6. FastAPI Swagger UI & Live Review Submission
![FastAPI Swagger documentation](screenshots/08_fastapi_swagger.png)
*Interactive OpenAPI / Swagger UI at `http://127.0.0.1:8000/docs`.*

![Live review submission and NLP response](screenshots/review_submission_response.png)
*Submitting a review via the UI calls `POST /reviews`, persists it in PostgreSQL, and returns structured sentiment, aspect, complaint, and topic JSON.*

---

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/invekkr/Product-Review-intelligent-System.git
cd Product-Review-intelligent-System
```

### 2. Create a virtual environment and install dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords')"
```

### 3. Configure environment variables
```bash
cp .env.example .env
```

Edit `.env`:
```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/product_reviews
API_BASE_URL=http://127.0.0.1:8000
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 4. Prepare the dataset (already committed in `data/`, optional to re-run)
```bash
python data/download_amazon_2023.py
python data/prepare_data.py
```

### 5. Initialize PostgreSQL, ingest reviews, and run NLP analysis
Ensure PostgreSQL is running and the target database exists, then run:
```bash
python -m database.init_db
python -m database.ingest
python -m database.analyze_all
```

### 6. Start FastAPI and Streamlit
```bash
# Terminal 1 — FastAPI backend
uvicorn main:app --reload

# Terminal 2 — Streamlit dashboard
streamlit run dashboard/app.py
```

- FastAPI API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

### 7. Run automated tests
```bash
pytest -v
```

---

## API Documentation

Interactive documentation is available at `http://127.0.0.1:8000/docs` when FastAPI is running.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Application status and Gemini configuration flag |
| `GET` | `/health` | Database connectivity and product/review totals |
| `GET` | `/categories` | Product count, review count, and average rating per category |
| `GET` | `/overview?category=...` | Aggregated KPIs, sentiment split, aspects, complaints, and topics |
| `GET` | `/products?category=...&search=...` | Filtered and paginated product catalog |
| `GET` | `/products/{product_id}` | Single product metadata and summary stats |
| `GET` | `/products/{product_id}/reviews` | Paginated reviews with NLP analysis (filterable by sentiment) |
| `GET` | `/products/{product_id}/analytics` | Full per-product analytics and aspect breakdown |
| `GET` | `/products/{product_id}/summary?refresh=false` | Cached or fresh Gemini review summary |
| `GET` | `/products/{product_id}/recommendations?refresh=false` | Cached or fresh Gemini improvement recommendations |
| `GET` | `/compare?product_ids=1,2&include_ai=false` | Side-by-side comparison for two or more products |
| `GET` | `/reviews` | Cross-category review search (category, sentiment, complaint flag, keyword) |
| `POST` | `/reviews` | Validate, store, deduplicate, analyze, and return NLP output for a new review |

---

## Docker Setup

`docker-compose.yml` defines three services: `db` (PostgreSQL 15 with healthcheck and persistent volume), `api` (FastAPI on port `8000`), and `dashboard` (Streamlit on port `8501`).

```bash
# Start all services
docker compose up --build

# Stop all services
docker compose down
```

*Validation note:* `docker-compose.yml` passed syntax validation (`docker compose config --quiet`). Live container startup requires an active Docker daemon.

---

## Project Structure

```text
Product-Review-intelligent-System/
├── data/
│   ├── download_amazon_2023.py   # Streams 5,000 reviews/category from McAuley Lab
│   ├── prepare_data.py           # Cleans raw JSONL files into reviews_cleaned.csv
│   ├── raw/                      # Original category JSONL samples (6 files)
│   └── processed/                # Cleaned dataset (reviews_cleaned.csv)
├── notebooks/
│   └── review_analysis.ipynb     # Executed multi-category EDA notebook
├── database/
│   ├── connection.py             # SQLAlchemy engine, psycopg2 normalization & get_db()
│   ├── models.py                 # Product, Review, ReviewAnalysis, AIInsightCache tables
│   ├── init_db.py                # Table creation & duplicate-safe insert helpers
│   ├── ingest.py                 # Idempotent CSV -> PostgreSQL loader
│   └── analyze_all.py            # Batch NLP runner -> review_analysis table
├── nlp/
│   ├── preprocessing.py          # HTML strip, URL cleanup, negation-safe tokenization
│   ├── sentiment.py              # NLTK VADER text sentiment classification
│   ├── aspect_analysis.py        # Category-aware aspect sentiment extraction
│   ├── complaint_detection.py    # Negation-aware rule-based complaint detector
│   ├── topic_extraction.py       # TF-IDF corpus terms & readable topic grouping
│   └── pipeline.py               # Combined analyze_review() entry point
├── services/
│   ├── analytics.py              # Shared aggregation queries for API & Gemini
│   └── gemini_service.py         # Optional cached Google Gemini API wrapper
├── dashboard/
│   └── app.py                    # Multi-category Streamlit + Plotly dashboard
├── tests/
│   ├── test_nlp.py               # Unit tests across all 6 categories
│   └── test_api.py               # FastAPI + PostgreSQL integration tests
├── screenshots/                  # Genuine app, API, and EDA screenshots
├── demo/
│   ├── product-review-intelligent-system-walkthrough.mp4  # 5:41 1080p walkthrough video
│   ├── demo-thumbnail.png                                 # Real-screenshot video thumbnail
│   └── walkthrough_script.md                              # 7-scene narration script
├── main.py                       # FastAPI REST API application
├── schemas.py                    # Pydantic request/response schemas
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Shared image definition for API & dashboard
├── docker-compose.yml            # PostgreSQL + FastAPI + Streamlit stack
├── .dockerignore
├── .env.example
├── .gitignore
├── README.md                     # Portfolio overview & setup guide
└── README_WORKING.md             # Detailed technical architecture & flow
```

---

## Testing and Evaluation

### Automated Tests (`pytest -v`)
- **Result:** **13 / 13 passed** in `1.43s`
- **NLP unit tests (`tests/test_nlp.py`):** HTML/URL cleanup and negation preservation, VADER polarity labels, Electronics mixed-aspect scoring, aspect detection across all 6 categories, negation-safe complaint detection, TF-IDF + topic aggregation, and combined pipeline.
- **API integration tests (`tests/test_api.py`):** `/`, `/health`, `/categories` (all 6 present), `/overview` filtering, `/products`, pagination, `/compare`, 400/404 handling, Gemini missing-key fallback, and `POST /reviews` creation + duplicate prevention + cleanup.

### Actual VADER vs. Star-Rating Comparison (28,960 Rows)
Comparing text-only VADER sentiment against star-rating baselines (`4–5★` Positive, `3★` Neutral, `1–2★` Negative) stored in PostgreSQL:

| Metric | Actual Result |
|---|---:|
| Overall exact agreement | **82.97%** (`24,029 / 28,960`) |
| Positive (`4–5★`) agreement | **93.32%** (`22,485 / 24,095`) |
| Negative (`1–2★`) agreement | **49.69%** (`1,364 / 2,745`) |

*Takeaway:* Lexicon-based VADER handles strongly worded praise well, but matter-of-fact defect descriptions (e.g., *"stopped working"*, *"doesn't fit"*) often score near neutral — which is why pairing VADER with a separate rule-based complaint detector significantly improves negative-issue surfacing.

---

## Limitations and Future Improvements

**Current limitations:**
- Lexicon-based VADER misses sarcasm and understated negative reviews (`49.69%` agreement on 1–2★ reviews).
- Averaging multiple clauses referencing the same aspect (e.g., title + body) can soften negative aspect scores when mixed phrasing appears.
- Live Gemini outputs require configuring your own `GEMINI_API_KEY` in `.env` (not included in the repo); verified live with `gemini-3.5-flash-lite` across summary, caching, recommendations, and comparison endpoints.
- Only 157 of 5,000 raw `Books` reviews matched titles from the 25 MB metadata prefix; the remainder use `parent_asin` placeholders.
- Live Docker containers were not started in this environment because Docker Desktop was stopped (compose syntax is validated).

**Planned improvements:**
- Expand metadata lookup for `Books` and `Home and Kitchen` titles.
- Add optional transformer-based sentiment comparison (offline benchmark) alongside VADER.
- Support custom user-defined aspect dictionaries and CSV/PDF report exports in Streamlit.
- Enable live Gemini summaries by setting `GEMINI_API_KEY` in `.env` during deployment.

---

## Documentation and Credits

- **Detailed Technical Guide:** [README_WORKING.md](README_WORKING.md)
- **Technical Walkthrough Video:** [demo/product-review-intelligent-system-walkthrough.mp4](demo/product-review-intelligent-system-walkthrough.mp4) (`5:41`, 1080p HD, `13.96 MB`)
- **EDA Notebook:** [notebooks/review_analysis.ipynb](notebooks/review_analysis.ipynb)
- **Walkthrough Script:** [demo/walkthrough_script.md](demo/walkthrough_script.md)
- **Dataset Source:** [Amazon Reviews 2023 — McAuley Lab, UC San Diego](https://amazon-reviews-2023.github.io/)
- **Interactive API Docs:** `http://127.0.0.1:8000/docs` (when running locally)

**License:** No separate license file is currently included in this repository. All review data belongs to the original **Amazon Reviews 2023** release by McAuley Lab.
