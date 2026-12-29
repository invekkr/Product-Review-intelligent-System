"""Category-aware aspect-based sentiment analysis using keyword matching + VADER.

Each of the six Amazon Reviews 2023 categories has tailored aspect keywords so
we analyze aspects that actually matter for that product type (e.g., Fit & Size
for Clothing, Scent for Beauty, Story & Plot for Books).
"""

import re
from nlp.preprocessing import clean_text, split_sentences
from nlp.sentiment import _get_analyzer


# Category-specific aspect dictionaries
CATEGORY_ASPECTS: dict[str, dict[str, list[str]]] = {
    "Electronics": {
        "Battery": ["battery", "charge", "charging", "charger", "power bank", "battery life", "drain", "drains"],
        "Camera": ["camera", "photo", "photos", "picture quality", "lens", "video quality", "selfie"],
        "Display": ["screen", "display", "brightness", "resolution", "pixels", "monitor", "touchscreen", "glare"],
        "Performance": ["fast", "slow", "lag", "speed", "performance", "freeze", "freezes", "crash", "responsive", "processor"],
        "Sound Quality": ["sound", "audio", "speaker", "speakers", "bass", "volume", "microphone", "mic", "noise cancelling"],
        "Build Quality": ["build", "durable", "durability", "plastic", "sturdy", "fragile", "flimsy", "quality", "cord", "cable"],
        "Connectivity": ["bluetooth", "wifi", "wi-fi", "pair", "pairing", "connect", "connection", "disconnect", "signal", "usb"],
        "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money", "deal", "affordable"],
    },
    "Clothing, Shoes and Jewelry": {
        "Fit & Size": ["fit", "fits", "fitting", "size", "sizing", "tight", "loose", "runs small", "runs large", "true to size", "narrow", "wide", "length"],
        "Comfort": ["comfort", "comfortable", "uncomfortable", "comfy", "soft", "scratchy", "itchy", "cushion", "support", "arch"],
        "Material & Fabric": ["fabric", "material", "cotton", "leather", "stitching", "seam", "seams", "zipper", "thin", "thick", "stretch"],
        "Appearance & Style": ["style", "stylish", "cute", "looks", "design", "fashion", "flattering", "shape", "ugly"],
        "Color": ["color", "colour", "fade", "faded", "shade", "bright", "dark", "pictured"],
        "Durability": ["durable", "durability", "wear", "washed", "wash", "shrink", "shrank", "fell apart", "ripped", "torn", "lasted"],
        "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money", "affordable"],
    },
    "Home and Kitchen": {
        "Build Quality": ["quality", "sturdy", "flimsy", "heavy duty", "solid", "plastic", "metal", "handle", "lid", "seal"],
        "Ease of Use": ["easy to use", "easy", "assemble", "assembly", "install", "installation", "instructions", "setup", "button", "switch"],
        "Cleaning & Maintenance": ["clean", "cleaning", "wash", "dishwasher", "stain", "stains", "rust", "rusted", "wipe", "maintenance"],
        "Size & Capacity": ["size", "large", "small", "compact", "space", "capacity", "holds", "fits", "big", "tiny"],
        "Performance": ["works", "work", "suction", "heat", "heats", "cool", "cools", "blade", "sharp", "leak", "leaks", "quiet", "noisy", "loud"],
        "Appearance": ["looks", "look", "design", "color", "finish", "match", "kitchen", "decor", "modern", "scratched"],
        "Durability": ["durable", "durability", "last", "lasted", "broke", "broken", "cracked", "bent", "peeling"],
        "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money", "affordable"],
    },
    "Beauty and Personal Care": {
        "Scent & Fragrance": ["scent", "smell", "smells", "fragrance", "odor", "perfume", "stink", "reeks", "gasoline", "chemical"],
        "Texture & Feel": ["texture", "greasy", "sticky", "creamy", "smooth", "thick", "watery", "lightweight", "heavy", "absorbs", "absorption"],
        "Effectiveness": ["works", "worked", "results", "effective", "glow", "moisturizes", "moisture", "hydrating", "cleared", "softened", "coverage"],
        "Skin & Hair Compatibility": ["skin", "sensitive", "rash", "irritation", "irritate", "itch", "breakout", "acne", "allergy", "dry", "oily", "hair", "scalp"],
        "Packaging": ["package", "packaging", "bottle", "pump", "cap", "lid", "leak", "leaked", "spilled", "broken", "sealed"],
        "Ingredients": ["ingredients", "natural", "organic", "alcohol", "paraben", "sulfate", "formula", "color"],
        "Longevity": ["lasts", "last", "lasting", "all day", "wear off", "fades", "hours", "stay"],
        "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money", "affordable", "sample"],
    },
    "Books": {
        "Story & Plot": ["story", "plot", "ending", "twist", "storyline", "predictable", "boring", "engaging", "page turner", "hooked"],
        "Writing Style": ["writing", "written", "author", "style", "prose", "flow", "read", "readable", "wordy", "grammar", "editing"],
        "Characters": ["character", "characters", "protagonist", "hero", "heroine", "villain", "relatable", "development"],
        "Pacing": ["pace", "pacing", "slow", "fast", "drag", "dragged", "long", "short", "chapters"],
        "Content & Value": ["informative", "helpful", "educational", "useful", "learn", "learned", "insight", "practical", "recipes", "guide", "research"],
        "Print & Physical Quality": ["paper", "pages", "page", "print", "printing", "binding", "cover", "hardcover", "paperback", "font", "pictures", "illustrations"],
        "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money"],
    },
    "Sports and Outdoors": {
        "Durability": ["durable", "durability", "sturdy", "strong", "tough", "broke", "broken", "ripped", "torn", "leak", "lasted"],
        "Comfort & Fit": ["comfort", "comfortable", "comfy", "fit", "fits", "size", "sizing", "padding", "strap", "straps", "cushioned"],
        "Performance": ["works", "performance", "workout", "training", "grip", "hold", "holds", "warm", "insulated", "accurate", "bright"],
        "Portability & Weight": ["lightweight", "heavy", "weight", "portable", "compact", "carry", "pack", "fold", "travel"],
        "Ease of Setup": ["easy", "setup", "set up", "assemble", "assembly", "instructions", "inflate", "adjust"],
        "Weather Resistance": ["waterproof", "water", "rain", "wind", "cold", "heat", "weather", "sweat", "rust"],
        "Safety": ["safe", "safety", "slip", "non-slip", "secure", "lock", "stable", "wobble", "sharp"],
        "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money", "affordable"],
    },
}

DEFAULT_ASPECTS: dict[str, list[str]] = {
    "Quality": ["quality", "sturdy", "flimsy", "durable", "well made", "poorly made"],
    "Performance": ["works", "work", "fast", "slow", "reliable", "effective"],
    "Usability": ["easy", "difficult", "hard to use", "simple", "setup"],
    "Packaging": ["package", "packaging", "box", "damaged", "sealed"],
    "Price / Value": ["price", "value", "worth", "cheap", "expensive", "money"],
}

# Contrast words split a single sentence like "Camera is great, but battery drains fast"
CONTRAST_SPLIT_RE = re.compile(r"\b(?:but|however|although|though|except|yet)\b", re.IGNORECASE)

# Quick domain sentiment hints where VADER sometimes stays neutral
DOMAIN_NEGATIVE_HINTS = [
    "runs small", "runs large", "too tight", "too loose", "too small", "too big",
    "battery drains", "drains fast", "drains quickly", "stopped working", "fell apart",
    "broke after", "leaks", "leaked", "spilled", "reeks", "hard to use", "doesn't fit",
    "did not fit", "not fit", "scratched", "used item", "page buckled", "poorly edited",
    "predictable", "dragged", "too slow", "poor quality", "low quality", "no support",
]
DOMAIN_POSITIVE_HINTS = [
    "fits great", "fits perfectly", "true to size", "runs true", "easy to use",
    "easy to clean", "easy to assemble", "page turner", "well written", "well made",
    "great quality", "great value", "good value", "worth every penny", "lasts all day",
    "smells amazing", "smells great", "very comfortable", "super comfy", "highly recommend",
]


def get_aspects_for_category(category: str | None) -> dict[str, list[str]]:
    """Return the aspect keyword mapping for a product category."""
    if category and category in CATEGORY_ASPECTS:
        return CATEGORY_ASPECTS[category]
    return DEFAULT_ASPECTS


def _score_clause(clause: str) -> tuple[str, float]:
    """Score a short aspect-containing clause with VADER plus small domain hints."""
    cleaned = clean_text(clause, keep_case=True)
    score = _get_analyzer().polarity_scores(cleaned)["compound"]
    lower = cleaned.lower()

    for phrase in DOMAIN_NEGATIVE_HINTS:
        if phrase in lower:
            score -= 0.35
    for phrase in DOMAIN_POSITIVE_HINTS:
        if phrase in lower:
            score += 0.35

    score = max(-1.0, min(1.0, score))
    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return label, round(score, 4)


def _match_keyword(text_lower: str, keyword: str) -> bool:
    """Match whole words or phrases cleanly."""
    pattern = r"\b" + re.escape(keyword) + r"\b"
    return re.search(pattern, text_lower) is not None


def extract_aspects(
    review_text: str,
    review_title: str = "",
    product_category: str | None = None,
) -> list[dict]:
    """Identify category-relevant aspects and sentiment for each mentioned aspect."""
    aspect_map = get_aspects_for_category(product_category)
    combined = f"{review_title}. {review_text}".strip() if review_title else review_text
    sentences = split_sentences(combined)

    # Split sentences on contrast words so opposite sentiments stay separated
    clauses: list[str] = []
    for sent in sentences:
        parts = [p.strip() for p in CONTRAST_SPLIT_RE.split(sent) if len(p.strip()) >= 3]
        clauses.extend(parts or [sent])

    aspect_scores: dict[str, list[tuple[float, str]]] = {}
    for clause in clauses:
        clause_lower = clause.lower()
        for aspect_name, keywords in aspect_map.items():
            if any(_match_keyword(clause_lower, kw) for kw in keywords):
                _, score = _score_clause(clause)
                aspect_scores.setdefault(aspect_name, []).append((score, clause))

    results = []
    for aspect_name, entries in aspect_scores.items():
        avg_score = round(sum(s for s, _ in entries) / len(entries), 4)
        if avg_score >= 0.05:
            sentiment = "Positive"
        elif avg_score <= -0.05:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        best_clause = max(entries, key=lambda x: abs(x[0]))[1][:180]
        results.append(
            {
                "aspect": aspect_name,
                "sentiment": sentiment,
                "score": avg_score,
                "context": best_clause,
            }
        )

    return results
