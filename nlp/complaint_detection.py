"""Rule-based complaint detection across all six Amazon product categories."""

import re
from nlp.preprocessing import split_sentences


# Ordered from most specific to most general so the primary category is informative
COMPLAINT_RULES: dict[str, list[str]] = {
    "Battery / Charging Issue": [
        "battery drains", "battery died", "battery life is terrible", "battery life is poor",
        "won't charge", "doesn't charge", "not charging", "stopped charging",
        "charger broke", "charger stopped", "dead battery", "holds no charge",
    ],
    "Defective / Not Working": [
        "stopped working", "doesn't work", "does not work", "didn't work", "did not work",
        "won't turn on", "dead on arrival", "defective", "malfunction", "broken out of the box",
        "failed after", "quit working", "useless", "junk", "garbage", "lemon", "faulty",
        "not working", "won't connect", "keeps disconnecting", "keeps freezing",
    ],
    "Damaged / Packaging Issue": [
        "arrived damaged", "damaged packaging", "damaged box", "cracked screen", "cracked",
        "shattered", "dented", "scratched", "used item", "looked used", "opened package",
        "already opened", "torn box", "leaked in", "spilled", "liquid in", "packaging was ruined",
        "arrived broken", "came broken", "came damaged",
    ],
    "Missing Parts / Wrong Item": [
        "missing parts", "missing accessories", "missing piece", "missing", "wrong item",
        "wrong color", "wrong size", "wrong product", "not as described", "not as pictured",
        "different from", "incomplete", "false advertising", "counterfeit", "fake", "knockoff",
    ],
    "Sizing / Fit Issue": [
        "runs too small", "runs very small", "way too small", "way too big", "way too large",
        "too tight", "too loose", "didn't fit", "doesn't fit", "does not fit", "poor fit",
        "wrong sizing", "uncomfortable", "blisters", "pinches", "too narrow", "too wide",
    ],
    "Scent / Irritation / Quality Issue": [
        "reeks of", "smells terrible", "smells awful", "smells like gasoline",
        "chemical smell", "horrible smell", "bad smell", "migraine", "rash", "irritation",
        "irritated", "allergic reaction", "breakout", "broke me out", "itchy", "burning sensation",
    ],
    "Delivery / Shipping Issue": [
        "arrived late", "late delivery", "shipping took", "delayed", "lost package",
        "never arrived", "never received", "terrible shipping", "left in the rain",
    ],
    "Customer Service / Refund": [
        "poor customer service", "terrible customer service", "horrible customer service",
        "no refund", "won't refund", "hard to return", "returned it", "returning it",
        "going back", "sending it back", "sent it back", "had to return", "waste of money",
        "total waste", "complete waste", "do not buy", "don't buy", "never buy again",
        "avoid this",
    ],
    "Poor Quality / Durability": [
        "poor quality", "terrible quality", "bad quality", "cheap quality", "low quality",
        "cheaply made", "poorly made", "fell apart", "falling apart", "ripped", "tore",
        "shrank", "faded", "rusted", "peeling", "broke after", "only lasted", "stopped holding",
        "flimsy", "leaks", "leaked",
    ],
    "Content / Print Issue": [
        "not a watercolor book", "paper buckled", "misprints", "typos", "missing pages",
        "ripped pages", "poorly written", "poorly edited", "too boring", "couldn't finish",
        "waste of time", "terrible book", "awful book",
    ],
}

# Phrases indicating the customer is actually praising or negating a complaint
NEGATED_COMPLAINT_RE = re.compile(
    r"\b(?:no|not|never|without|zero)\s+(?:issues?|problems?|complaints?|damage|leaks?|defects?|smell|irritation|missing)\b",
    re.IGNORECASE,
)


def _match_phrase(text_lower: str, phrase: str) -> bool:
    if " " in phrase:
        return phrase in text_lower
    return re.search(r"\b" + re.escape(phrase) + r"\b", text_lower) is not None


def detect_complaint(
    review_text: str,
    review_title: str = "",
    sentiment: str | None = None,
    rating: int | None = None,
) -> dict:
    """Detect whether a review contains a complaint, its category, and matching snippet."""
    combined = f"{review_title}. {review_text}".strip() if review_title else review_text
    sentences = split_sentences(combined)

    for sentence in sentences:
        # Strip benign phrases like "no damage" or "never had issues" before matching
        scrubbed = NEGATED_COMPLAINT_RE.sub(" ", sentence).lower()
        for category, phrases in COMPLAINT_RULES.items():
            for phrase in phrases:
                if _match_phrase(scrubbed, phrase):
                    return {
                        "complaint_flag": True,
                        "complaint_category": category,
                        "complaint_text": sentence[:280],
                    }

    # Catch clearly negative low-rated reviews even without an exact keyword hit
    if rating is not None and rating <= 2 and sentiment == "Negative":
        snippet = sentences[0][:280] if sentences else combined[:280]
        return {
            "complaint_flag": True,
            "complaint_category": "General Dissatisfaction",
            "complaint_text": snippet,
        }

    return {
        "complaint_flag": False,
        "complaint_category": None,
        "complaint_text": None,
    }
