# How the Product Review Intelligent System Works

This document explains the end-to-end architecture and data flow of the application. It is updated as each component is implemented.

## High-Level Architecture

```text
Customer Reviews (CSV)
        |
        v
Data Loading & Cleaning
        |
        v
PostgreSQL Database (products, reviews, review_analysis)
        |
        v
FastAPI Backend
        |
        v
NLP Pipeline (preprocessing -> sentiment -> aspects -> complaints -> topics)
        |
        v
Results Aggregation (Python)
        |
        v
Google Gemini API (summaries, recommendations, comparisons)
        |
        v
Streamlit + Plotly Dashboard
```

## Key Design Principle

Routine text analysis runs locally using fast, deterministic Python and classic NLP tools (NLTK VADER, keyword rules, and TF-IDF). The Google Gemini API is only called with aggregated statistics and representative snippets to produce contextual summaries, product improvement recommendations, and product comparisons.
