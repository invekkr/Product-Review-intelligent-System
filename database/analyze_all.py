"""Run the category-aware NLP pipeline over all unanalyzed reviews in PostgreSQL."""

import time
from database.connection import SessionLocal
from database.init_db import init_db
from database.models import Review, ReviewAnalysis
from nlp.pipeline import analyze_review


def run_batch_analysis(batch_size: int = 1000) -> dict:
    """Analyze every review that does not yet have a row in review_analysis."""
    init_db()
    db = SessionLocal()
    t0 = time.time()
    analyzed_count = 0

    try:
        analyzed_ids = {r[0] for r in db.query(ReviewAnalysis.review_id).all()}
        pending = (
            db.query(Review)
            .filter(~Review.id.in_(analyzed_ids) if analyzed_ids else True)
            .all()
        )
        print(f"Reviews pending NLP analysis: {len(pending):,}")

        batch = []
        for review in pending:
            result = analyze_review(
                review_text=review.review_text,
                review_title=review.review_title,
                rating=review.rating,
                product_category=review.product_category,
            )
            batch.append(
                ReviewAnalysis(
                    review_id=review.id,
                    sentiment=result["sentiment"],
                    sentiment_score=result["sentiment_score"],
                    extracted_aspects=result["extracted_aspects"],
                    complaint_flag=result["complaint_flag"],
                    complaint_category=result["complaint_category"],
                    complaint_text=result["complaint_text"],
                    extracted_topics=result["extracted_topics"],
                )
            )
            analyzed_count += 1

            if len(batch) >= batch_size:
                db.bulk_save_objects(batch)
                db.commit()
                batch.clear()
                print(f"  Analyzed {analyzed_count:,}/{len(pending):,} ({time.time() - t0:.1f}s)")

        if batch:
            db.bulk_save_objects(batch)
            db.commit()

        summary = {
            "newly_analyzed": analyzed_count,
            "total_analyzed": db.query(ReviewAnalysis).count(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"NLP batch analysis complete: {summary}")
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    run_batch_analysis()
