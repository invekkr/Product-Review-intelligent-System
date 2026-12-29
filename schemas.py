"""Pydantic schemas for FastAPI request validation and responses."""

from datetime import date
from pydantic import BaseModel, Field


class ReviewCreateRequest(BaseModel):
    product_id: int | None = Field(default=None, description="Existing product ID")
    product_name: str | None = Field(default=None, max_length=600, description="Name if creating a new product")
    product_category: str = Field(default="Electronics", max_length=120)
    brand: str = Field(default="Unknown", max_length=200)
    review_title: str = Field(default="", max_length=600)
    review_text: str = Field(..., min_length=5, max_length=10000)
    rating: int = Field(..., ge=1, le=5)
    review_date: date | None = None
    verified_purchase: bool | None = True


class AspectResult(BaseModel):
    aspect: str
    sentiment: str
    score: float
    context: str


class ReviewAnalysisResponse(BaseModel):
    review_id: int
    product_id: int
    product_name: str
    product_category: str
    created: bool
    sentiment: str
    sentiment_score: float
    extracted_aspects: list[dict]
    complaint_flag: bool
    complaint_category: str | None
    complaint_text: str | None
    extracted_topics: list[str]
