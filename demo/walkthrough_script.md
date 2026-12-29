# Technical Walkthrough Video Script & Production Plan

**Target Duration:** ~5 minutes 45 seconds (7 scenes)  
**Target Output:** `demo/product-review-intelligent-system-walkthrough.mp4`  
**Thumbnail:** `demo/demo-thumbnail.png`  
**Tone:** Developer explaining their own project clearly to a technical interviewer.

---

## Scene 1 — Project Introduction (0:00 – 0:30)
- **Visual:** Terminal showing repository overview + README architecture diagram (Mermaid rendered on GitHub).
- **Narration:**
  > "Hi, I built the Product Review Intelligent System to solve a common e-commerce problem: manually reading thousands of customer reviews across different product categories is slow and inconsistent. This app uses Python, FastAPI, PostgreSQL, NLTK VADER, Scikit-learn, Streamlit, Plotly, and optional Google Gemini integration. The key design choice is keeping routine NLP local and fast, while reserving Gemini strictly for aggregated summaries and improvement recommendations."

## Scene 2 — Dataset & PostgreSQL Database (0:30 – 1:15)
- **Visual:** Run `head -n 2 data/raw/Electronics_raw.jsonl`, show `notebooks/review_analysis.ipynb` category table, then run `psql` showing `\dt` and row counts across `products`, `reviews`, `review_analysis`, and `ai_insights`.
- **Narration:**
  > "Instead of synthetic data or a single small product file, I streamed 5,000 genuine reviews from six categories of the official McAuley Lab Amazon Reviews 2023 dataset—Electronics, Clothing Shoes and Jewelry, Home and Kitchen, Beauty and Personal Care, Books, and Sports and Outdoors—giving 30,000 raw reviews and 28,960 cleaned reviews across 3,012 products. Everything is normalized in PostgreSQL with SHA-256 hash deduplication so re-running ingestion never creates duplicate rows."

## Scene 3 — Category-Aware NLP Pipeline (1:15 – 2:30)
- **Visual:** Walk through `nlp/preprocessing.py`, `nlp/sentiment.py`, `nlp/aspect_analysis.py`, `nlp/complaint_detection.py`, and `nlp/topic_extraction.py`. Run a live Python snippet analyzing:
  `"The camera quality is excellent, but the battery drains very quickly."`
- **Narration:**
  > "Preprocessing strips HTML tags and URLs while preserving negation words and punctuation cues for VADER. Sentiment is scored directly from review text rather than copying star ratings. For aspect-based sentiment, each of the six categories has its own keyword dictionary—for example, Battery and Camera for Electronics, Fit and Fabric for Clothing, and Story and Pacing for Books. Splitting sentences on contrast words like 'but' lets this review score Camera as positive and Battery as negative, while complaint rules flag 'Battery / Charging Issue' without falsely triggering on phrases like 'no issues'."

## Scene 4 — Google Gemini API Layer (2:30 – 3:15)
- **Visual:** Show `services/gemini_service.py`, highlighting `ai_insights` caching and the compact aggregated payload sent to `google-genai`. Call `GET /products/1/summary` to demonstrate graceful fallback (or live JSON when `GEMINI_API_KEY` is configured).
- **Narration:**
  > "Sending 28,000 raw reviews to an LLM would be expensive and slow. Instead, Python aggregates sentiment splits, aspect scores, complaint counts, and up to five short complaint snippets first, and only sends that compact summary to Gemini. Responses are cached in PostgreSQL inside `ai_insights` so repeated views don't burn API quota, and the entire system keeps working cleanly with a clear error message if `GEMINI_API_KEY` isn't configured."

## Scene 5 — FastAPI Backend & Swagger UI (3:15 – 4:10)
- **Visual:** Open `http://127.0.0.1:8000/docs`, execute `GET /health`, `GET /categories`, and `POST /reviews` with a live sample review, showing the stored analysis returned immediately.
- **Narration:**
  > "The FastAPI backend exposes REST endpoints for health checks, category summaries, filtered product catalogs, paginated reviews, per-product analytics, side-by-side comparisons, Gemini summaries, and live review submission. When a new review hits `POST /reviews`, Pydantic validates the input, PostgreSQL stores it with duplicate protection, the NLP pipeline runs immediately, and the structured analysis is returned."

## Scene 6 — Streamlit Analytics Dashboard (4:10 – 5:20)
- **Visual:** Live walkthrough of `http://localhost:8501`:
  1. Overview across all 6 categories (KPIs, sentiment pie, category bar, aspects, complaints, topics)
  2. Switch category filter from `All` → `Electronics` → `Beauty and Personal Care` (highlight dynamic aspect changes)
  3. Open **Product Deep Dive**
  4. Open **Product Comparison** and compare multiple products side by side
  5. Open **Review Explorer** and filter `Complaints only`
- **Narration:**
  > "The Streamlit dashboard connects directly to FastAPI so every metric and Plotly chart reflects live PostgreSQL records. Switching between Electronics and Beauty updates the aspect breakdown automatically—showing Build Quality and Sound Quality for Electronics, and Skin Compatibility and Scent for Beauty. Users can also inspect individual products, compare multiple products side by side, search complaints, and submit new reviews right from the UI."

## Scene 7 — Docker Compose & Wrap-Up (5:20 – 5:50)
- **Visual:** Show `Dockerfile` and `docker-compose.yml` (`db`, `api`, `dashboard`), display GitHub repository URL (`https://github.com/invekkr/Product-Review-intelligent-System`).
- **Narration:**
  > "Finally, Docker Compose packages PostgreSQL, FastAPI, and Streamlit into three connected services so anyone can launch the entire stack with `docker compose up --build`. All tests pass with pytest, and the full source code, EDA notebook, screenshots, and documentation are available on GitHub. Thanks for watching!"

---

## Recording & Export Notes
1. Start services: PostgreSQL, `uvicorn main:app`, and `streamlit run dashboard/app.py`.
2. Record live screen + mic narration (e.g., OBS Studio or QuickTime Screen Recording at 1920×1080, 30 fps) following Scenes 1–7 above.
3. Optional narration/post-processing: add subtitles matching this script and export as `demo/product-review-intelligent-system-walkthrough.mp4` (`H.264` + `AAC`, `-movflags +faststart`).
4. Note: Because automated headless browser recording is not a substitute for genuine spoken screen-recorded walkthroughs (and a screenshot slideshow is explicitly disallowed), the live script and thumbnail asset are provided here ready for recording.
