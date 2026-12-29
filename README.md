# Product Review Intelligent System

An AI-powered product review analytics application built with **Python**, **FastAPI**, **PostgreSQL**, **NLTK VADER**, **Scikit-learn**, **Google Gemini API**, and **Streamlit**.

> Status: Project setup complete. Implementation is in progress across structured milestones.

## Problem Statement

E-commerce products accumulate thousands of customer reviews, making manual analysis slow and error-prone. This system automates review analysis to surface:

- Overall customer sentiment (positive, neutral, negative)
- Aspect-level sentiment (e.g., battery, camera, display, sound quality, durability)
- Customer complaints and complaint categories
- Recurring discussion topics
- Contextual AI-generated summaries and improvement recommendations (via Google Gemini)
- Side-by-side product comparisons

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| NLP | NLTK (VADER), Scikit-learn (TF-IDF) |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL, SQLAlchemy |
| LLM Layer | Google Gemini API (`google-genai`) |
| Dashboard | Streamlit, Plotly |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |

## Planned Project Structure

```text
Product-Review-intelligent-System/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── review_analysis.ipynb
├── database/
│   ├── connection.py
│   └── models.py
├── nlp/
│   ├── preprocessing.py
│   ├── sentiment.py
│   ├── aspect_analysis.py
│   ├── complaint_detection.py
│   └── topic_extraction.py
├── services/
│   └── gemini_service.py
├── dashboard/
│   └── app.py
├── tests/
├── screenshots/
├── demo/
├── main.py
├── schemas.py
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── README.md
└── README_WORKING.md
```

## Quick Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/invekkr/Product-Review-intelligent-System.git
   cd Product-Review-intelligent-System
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your database URL and optional `GEMINI_API_KEY`.
