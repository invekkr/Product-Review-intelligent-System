"""SQLAlchemy ORM models for Amazon Reviews 2023 products, reviews, and analysis."""

from datetime import datetime, timezone
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from database.connection import Base


def utc_now():
    return datetime.now(timezone.utc)


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    parent_asin = Column(String(40), unique=True, nullable=True, index=True)
    product_name = Column(String(600), nullable=False, index=True)
    product_category = Column(String(120), nullable=False, index=True)
    brand = Column(String(200), nullable=False, default="Unknown")
    price = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    reviews = relationship("Review", back_populates="product", cascade="all, delete-orphan")


class Review(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True)
    product_category = Column(String(120), nullable=False, index=True)
    asin = Column(String(40), nullable=True)
    review_title = Column(String(600), nullable=False, default="")
    review_text = Column(Text, nullable=False)
    rating = Column(Integer, nullable=False, index=True)
    review_date = Column(Date, nullable=True, index=True)
    timestamp_ms = Column(BigInteger, nullable=True)
    user_id = Column(String(80), nullable=True)
    helpful_vote = Column(Integer, nullable=False, default=0)
    verified_purchase = Column(Boolean, nullable=True)
    review_hash = Column(String(64), unique=True, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    product = relationship("Product", back_populates="reviews")
    analysis = relationship(
        "ReviewAnalysis",
        back_populates="review",
        uselist=False,
        cascade="all, delete-orphan",
    )


class ReviewAnalysis(Base):
    __tablename__ = "review_analysis"

    id = Column(Integer, primary_key=True, index=True)
    review_id = Column(
        Integer,
        ForeignKey("reviews.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    sentiment = Column(String(20), nullable=False, index=True)
    sentiment_score = Column(Float, nullable=False)
    extracted_aspects = Column(JSON, nullable=False, default=list)
    complaint_flag = Column(Boolean, nullable=False, default=False, index=True)
    complaint_category = Column(String(120), nullable=True, index=True)
    complaint_text = Column(Text, nullable=True)
    extracted_topics = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    review = relationship("Review", back_populates="analysis")


class AIInsightCache(Base):
    """Caches Gemini-generated summaries, recommendations, and comparisons."""

    __tablename__ = "ai_insights"

    id = Column(Integer, primary_key=True, index=True)
    cache_key = Column(String(255), unique=True, nullable=False, index=True)
    insight_type = Column(String(50), nullable=False, index=True)
    product_id = Column(Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=True, index=True)
    content = Column(JSON, nullable=False)
    model_name = Column(String(120), nullable=False)
    review_count_snapshot = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
