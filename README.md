# Product Review Intelligent System

An AI-powered, multi-category e-commerce product review analytics system built with **Python**, **FastAPI**, **PostgreSQL**, **NLTK VADER**, **Scikit-learn**, **Google Gemini API**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Gemini_API-google--genai-4285F4?logo=google&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

> **Key Design Principle:** Routine review analysis (preprocessing, sentiment classification, category-aware aspect analysis, complaint detection, and topic extraction) runs locally using fast, understandable Python and classic NLP. **Google Gemini API** is used strictly as an enhancement layer on aggregated statistics to produce contextual summaries, improvement recommendations, and product comparisons.

---

## Problem Statement

E-commerce products receive thousands of reviews across vastly different categories. Manually reading them to identify recurring strengths, defects, and improvement areas is slow and inconsistent. This system automates multi-category review analysis to surface:

- Overall customer sentiment (`Positive`, `Neutral`, `Negative`) from actual review text
- **Category-aware aspect sentiment** tailored to each of the 6 product categories
- Specific customer complaints and complaint categories (with negation checks)
- Recurring discussion topics across reviews and products
- Contextual AI-generated summaries and improvement recommendations (via Gemini)
- Side-by-side product comparisons

---

## Dataset — Amazon Reviews 2023 (McAuley Lab)

We use the official **Amazon Reviews 2023** dataset curated by **McAuley Lab (UC San Diego)**:
- Official site: https://amazon-reviews-2023.github.io/
- Review files: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/<Category>.jsonl.gz`
- Metadata files: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_<Category>.jsonl.gz`

Instead of downloading multi-gigabyte archives, [`data/download_amazon_2023.py`](data/download_amazon_2023.py) uses **HTTP Range streaming** and incremental gzip decompression to sample **5,000 genuine reviews per category** (30,000 raw total) and enrich multi-review products with real titles, brands, and prices from matching metadata files.

### Actual Collected & Cleaned Counts

| Category | Raw Reviews | Cleaned Reviews | Unique Products | Real Metadata Titles (Raw) |
|---|---:|---:|---:|---:|
| Beauty and Personal Care | 5,000 | 4,860 | 390 | 5,000 |
| Books | 5,000 | 4,836 | 551 | 157 |
| Sports and Outdoors | 5,000 | 4,824 | 447 | 5,000 |
| Clothing, Shoes and Jewelry | 5,000 | 4,822 | 571 | 5,000 |
| Home and Kitchen | 5,000 | 4,813 | 509 | 2,807 |
| Electronics | 5,000 | 4,805 | 544 | 4,251 |
| **Total** | **30,000** | **28,960** | **3,012** | **22,215** |

During cleaning ([`data/prepare_data.py`](data/prepare_data.py)):
- **1,017** very short reviews (< 10 characters) removed
- **23** duplicate reviews removed
- HTML entities/tags stripped, epoch millisecond timestamps converted to `YYYY-MM-DD`, ratings validated in `1..5`
- Raw category files remain untouched in `data/raw/*_raw.jsonl`; cleaned dataset is saved in `data/processed/reviews_cleaned.csv`.

---

## Architecture

```mermaid
flowchart TD
    A["Amazon Reviews 2023\n(6 Official Category Streams)"] --> B["Data Cleaning\n(data/prepare_data.py)"]
    B --> C["PostgreSQL Database\n(products, reviews, review_analysis, ai_insights)"]
    C --> D["Category-Aware NLP Pipeline"]
    D --> D1["Sentiment Analysis\n(NLTK VADER)"]
    D --> D2["Aspect-Based Sentiment\n(Category Dictionaries)"]
    D --> D3["Complaint Detection\n(Rule + Negation Checks)"]
    D --> D4["Topic Extraction\n(TF-IDF + Grouping)"]
    D1 --> C
    D2 --> C
    D3 --> C
    D4 --> C
    C --> E["FastAPI REST API\n(main.py)"]
    E --> F["Results Aggregation\n(services/analytics.py)"]
    F --> G["Google Gemini API\n(Cached Summaries & Recommendations)"]
    F --> H["Streamlit + Plotly Dashboard\n(dashboard/app.py)"]
    G --> H
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| NLP | NLTK (VADER, stopwords), Scikit-learn (TF-IDF) |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL 15, SQLAlchemy 2.x, psycopg2-binary |
| LLM Layer | Google Gemini API (`google-genai` SDK) |
| Dashboard | Streamlit, Plotly |
| EDA Notebook | Jupyter, Matplotlib, Seaborn, Plotly |
| Containerization | Docker, Docker Compose |
| Testing | Pytest, HTTPX TestClient |

---

## Category-Aware Aspect Analysis

Rather than applying electronics aspects to every product, [`nlp/aspect_analysis.py`](nlp/aspect_analysis.py) chooses aspect keywords based on `product_category`:

- **Electronics:** Battery, Camera, Display, Performance, Sound Quality, Build Quality, Connectivity, Price / Value
- **Clothing, Shoes and Jewelry:** Fit & Size, Comfort, Material & Fabric, Appearance & Style, Color, Durability, Price / Value
- **Home and Kitchen:** Build Quality, Ease of Use, Cleaning & Maintenance, Size & Capacity, Performance, Appearance, Durability, Price / Value
- **Beauty and Personal Care:** Scent & Fragrance, Texture & Feel, Effectiveness, Skin & Hair Compatibility, Packaging, Ingredients, Longevity, Price / Value
- **Books:** Story & Plot, Writing Style, Characters, Pacing, Content & Value, Print & Physical Quality, Price / Value
- **Sports and Outdoors:** Durability, Comfort & Fit, Performance, Portability & Weight, Ease of Setup, Weather Resistance, Safety, Price / Value

Example review: *"The camera quality is excellent, but the battery drains very quickly."*
- `Camera` → **Positive**
- `Battery` → **Negative**
- Complaint detected → **Battery / Charging Issue**

---

## Project Structure

```text
Product-Review-intelligent-System/
├── data/
│   ├── download_amazon_2023.py   # Streams 5,000 reviews/category from McAuley Lab
│   ├── prepare_data.py           # Cleans raw JSONL files into reviews_cleaned.csv
│   ├── raw/                      # Untouched category JSONL files
│   └── processed/                # Cleaned CSV dataset
├── notebooks/
│   └── review_analysis.ipynb     # Completed multi-category EDA notebook
├── database/
│   ├── connection.py             # SQLAlchemy engine & session dependency
│   ├── models.py                 # Product, Review, ReviewAnalysis, AIInsightCache
│   ├── init_db.py                # Table creation & duplicate-safe insert helpers
│   ├── ingest.py                 # Idempotent CSV -> PostgreSQL loader
│   └── analyze_all.py            # Batch NLP pipeline -> review_analysis table
├── nlp/
│   ├── preprocessing.py          # HTML strip, whitespace clean, negation-safe tokens
│   ├── sentiment.py              # NLTK VADER sentiment classification
│   ├── aspect_analysis.py        # Category-aware aspect sentiment extraction
│   ├── complaint_detection.py    # Negation-aware complaint rules & categories
│   ├── topic_extraction.py       # TF-IDF terms & readable topic grouping
│   └── pipeline.py               # Combined analyze_review() helper
├── services/
│   ├── analytics.py              # Shared aggregation queries (overview/product/compare)
│   └── gemini_service.py         # Cached Google Gemini API summaries & recommendations
├── dashboard/
│   └── app.py                    # Multi-category Streamlit + Plotly dashboard
├── tests/
│   ├── test_nlp.py               # NLP unit tests across all 6 categories
│   └── test_api.py               # FastAPI + PostgreSQL integration tests
├── screenshots/                  # Actual screenshots from the running app
├── demo/                         # Walkthrough video assets
├── main.py                       # FastAPI REST API
├── schemas.py                    # Pydantic request/response models
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── README.md
└── README_WORKING.md
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Application status and Gemini configuration flag |
| `GET` | `/health` | Database connectivity and total product/review counts |
| `GET` | `/categories` | Review counts, product counts, and avg rating per category |
| `GET` | `/overview?category=...` | KPIs, sentiment split, aspects, complaints, and topics |
| `GET` | `/products?category=...&search=...` | Filtered product catalog |
| `GET` | `/products/{id}` | Single product details |
| `GET` | `/products/{id}/reviews?sentiment=...&page=1` | Paginated product reviews with NLP results |
| `GET` | `/products/{id}/analytics` | Detailed per-product analytics & aspect breakdown |
| `GET` | `/products/{id}/summary?refresh=false` | Cached or freshly generated Gemini review summary |
| `GET` | `/products/{id}/recommendations?refresh=false` | Cached or fresh Gemini improvement recommendations |
| `GET` | `/compare?product_ids=1,2&include_ai=false` | Side-by-side comparison across 2+ products |
| `GET` | `/reviews?category=...&complaint_only=...` | Cross-category review search & explorer |
| `POST` | `/reviews` | Validate, store, analyze, and return NLP output for a new review |

Swagger UI: `http://127.0.0.1:8000/docs`

---

## Installation & Running Locally

### 1. Clone and set up virtual environment
```bash
git clone https://github.com/invekkr/Product-Review-intelligent-System.git
cd Product-Review-intelligent-System
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords')"
```

### 2. Configure environment variables
```bash
cp .env.example .env
# Edit .env with your DATABASE_URL and optional GEMINI_API_KEY
```

### 3. Prepare data (already included in repo, optional to re-run)
```bash
python data/download_amazon_2023.py
python data/prepare_data.py
```

### 4. Initialize PostgreSQL, ingest reviews, and run NLP analysis
```bash
python -m database.init_db
python -m database.ingest
python -m database.analyze_all
```

### 5. Start FastAPI and Streamlit
```bash
# Terminal 1
uvicorn main:app --reload

# Terminal 2
streamlit run dashboard/app.py
```

- FastAPI: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

### 6. Run automated tests
```bash
pytest -v
```

---

## Running with Docker Compose

```bash
docker compose up --build
```

Services started:
- PostgreSQL 15 (`localhost:5432`)
- FastAPI (`http://localhost:8000`, Swagger at `/docs`)
- Streamlit Dashboard (`http://localhost:8501`)

To stop all services:
```bash
docker compose down
```

---

## Gemini API Configuration

1. Generate an API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Add it to `.env`:
   ```text
   GEMINI_API_KEY=your_real_api_key
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. Restart FastAPI. The app continues to work fully without a Gemini key — all NLP analytics, charts, comparisons, and review submissions operate offline, and AI endpoints clearly explain how to configure the key.

---

## Screenshots

### Walkthrough Thumbnail & Production Script
![Product Review Intelligent System Walkthrough](demo/demo-thumbnail.png)

> Live recording script (7 scenes, ~5m 45s): [`demo/walkthrough_script.md`](demo/walkthrough_script.md)

### Streamlit Overview (All 6 Categories)
![Streamlit Overview](screenshots/03_streamlit_overview.png)

### Category-Aware Aspect Sentiment, Complaints & Topics
![Aspects, Complaints and Topics](screenshots/10_aspects_complaints_topics.png)

| Electronics Aspects | Beauty & Personal Care Aspects |
|---|---|
| ![Electronics Aspects](screenshots/06_electronics_aspects.png) | ![Beauty Aspects](screenshots/07_beauty_aspects.png) |

### Product Deep Dive & Product Comparison
| Product Deep Dive | Product Comparison |
|---|---|
| ![Product Deep Dive](screenshots/04_product_deep_dive.png) | ![Product Comparison](screenshots/11_product_comparison.png) |

### Review Explorer & New Review Submission
| Review Explorer | Analyze New Review |
|---|---|
| ![Review Explorer](screenshots/05_review_explorer.png) | ![New Review Form](screenshots/09_new_review_form.png) |

### Dataset Preview, Rating Distribution & FastAPI Swagger UI
![Dataset Preview](screenshots/01_dataset_preview.png)
![Rating Distribution](screenshots/02_rating_distribution.png)
![FastAPI Swagger UI](screenshots/08_fastapi_swagger.png)

---

## Future Improvements

- Add scheduled incremental ingestion for newly posted reviews
- Support additional Amazon Reviews 2023 categories (e.g., Toys & Games, Automotive)
- Add user-defined custom aspect lists in the dashboard
- Export per-product analytics reports as PDF/CSV
