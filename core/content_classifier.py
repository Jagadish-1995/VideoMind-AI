
import json
import re

from core.llm_factory import get_llm


# --------------------------------------------------
# SUPPORTED CONTENT TYPES
# --------------------------------------------------

CONTENT_LABELS = {
    "meeting": "Business Meeting",
    "vlog": "Personal Vlog",
    "educational": "Educational Content",
    "news": "News / Commentary",
    "podcast": "Podcast / Interview",
    "entertainment": "Entertainment",
    "general": "General Content"
}


# --------------------------------------------------
# RULE-BASED CLASSIFICATION KEYWORDS
# --------------------------------------------------

KEYWORDS = {

    "meeting": [
        "team meeting",
        "business meeting",
        "project review",
        "meeting minutes",
        "meeting agenda",
        "weekly meeting",
        "daily standup",
        "sprint planning",
        "team discussion",
        "board meeting",
        "meeting discussion"
    ],

    "vlog": [
        "day in my life",
        "first day at",
        "my first day",
        "life at",
        "my experience",
        "personal experience",
        "travel vlog",
        "daily vlog",
        "college life",
        "office life",
        "onboarding experience",
        "travel experience",
        "my journey",
        "my daily routine"
    ],

    "educational": [
        "tutorial",
        "step by step",
        "how to",
        "learn python",
        "programming tutorial",
        "machine learning",
        "data science tutorial",
        "explained",
        "complete course",
        "beginner guide",
        "lecture",
        "lesson",
        "practical demonstration",
        "coding tutorial"
    ],

    "news": [
        "breaking news",
        "latest news",
        "company layoffs",
        "mass layoffs",
        "job cuts",
        "economic update",
        "political news",
        "current affairs",
        "news report",
        "reported that",
        "according to reports",
        "company announces",
        "government announces",
        "latest developments",
        "workforce reduction"
    ],

    "podcast": [
        "podcast",
        "podcast episode",
        "guest interview",
        "host interview",
        "interview with",
        "long form conversation",
        "expert discussion",
        "podcast conversation"
    ],

    "entertainment": [
        "comedy show",
        "funny video",
        "music video",
        "movie review",
        "movie trailer",
        "stand up comedy",
        "dance performance",
        "song performance",
        "short film",
        "entertainment show"
    ]
}


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# --------------------------------------------------
# RULE-BASED CLASSIFICATION
# --------------------------------------------------

def rule_based_classification(
    title: str,
    transcript: str
) -> dict:

    title_text = normalize_text(title)
    transcript_text = normalize_text(transcript)

    scores = {
        category: 0
        for category in KEYWORDS
    }

    matched_keywords = {
        category: []
        for category in KEYWORDS
    }

    # Title matches carry more weight than transcript matches.
    for category, keywords in KEYWORDS.items():

        for keyword in keywords:

            if keyword in title_text:

                scores[category] += 4
                matched_keywords[category].append(
                    f"Title: {keyword}"
                )

            elif keyword in transcript_text:

                scores[category] += 1
                matched_keywords[category].append(
                    f"Transcript: {keyword}"
                )

    # Additional contextual clues for meeting content.
    meeting_context = [
        "action items",
        "meeting participants",
        "agenda",
        "assigned tasks",
        "project status",
        "next steps"
    ]

    for phrase in meeting_context:

        if phrase in transcript_text:

            scores["meeting"] += 1
            matched_keywords["meeting"].append(phrase)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_category, best_score = ranked[0]
    second_score = ranked[1][1]

    # Require meaningful evidence and a clear score difference.
    if best_score >= 4 and best_score - second_score >= 2:

        confidence = min(
            0.95,
            0.60 + (best_score - second_score) * 0.05
        )

        return {
            "content_type": best_category,
            "content_label": CONTENT_LABELS[best_category],
            "confidence": round(confidence, 2),
            "reason": (
                "Rule-based classification. Matched clues: "
                + ", ".join(
                    matched_keywords[best_category][:5]
                )
            ),
            "classification_method": "rule_based"
        }

    return {
        "content_type": "uncertain",
        "content_label": "Classification Uncertain",
        "confidence": 0.0,
        "reason": "Insufficient rule-based evidence.",
        "classification_method": "requires_llm"
    }


# --------------------------------------------------
# LLM-BASED CLASSIFICATION
# --------------------------------------------------

def llm_classification(
    title: str,
    transcript: str
) -> dict:

    llm = get_llm(
        temperature=0,
        max_tokens=400
    )

    transcript_sample = transcript[:10000]

    prompt = f"""
You are an expert video content classifier.

Identify the actual purpose of the content.

Available categories:

1. meeting:
   Business meetings, team discussions, project reviews.

2. vlog:
   Personal experiences, daily activities, travel,
   lifestyle and first-day-at-work videos.

3. educational:
   Tutorials, lectures, technical explanations,
   programming lessons and learning content.

4. news:
   News reporting, current events, company updates,
   political and economic developments.

5. podcast:
   Long-form conversations, interviews and discussions.

6. entertainment:
   Comedy, storytelling, music, performances and movies.

7. general:
   Content that does not clearly fit another category.

IMPORTANT:
A YouTube video is not automatically a vlog.
Classify based on its actual content and purpose.

TITLE:
{title}

TRANSCRIPT:
{transcript_sample}

Return ONLY valid JSON:

{{
    "content_type": "one category from the list",
    "confidence": 0.0,
    "reason": "Short explanation"
}}
"""

    response = llm.invoke(prompt)

    response_text = response.content

    if isinstance(response_text, list):

        response_text = "".join(
            str(item) for item in response_text
        )

    match = re.search(
        r"\{.*\}",
        response_text,
        re.DOTALL
    )

    if not match:

        raise ValueError(
            "LLM did not return valid JSON."
        )

    result = json.loads(match.group())

    content_type = str(
        result.get("content_type", "general")
    ).lower().strip()

    if content_type not in CONTENT_LABELS:

        content_type = "general"

    confidence = float(
        result.get("confidence", 0)
    )

    confidence = max(
        0.0,
        min(1.0, confidence)
    )

    if confidence < 0.55:

        content_type = "general"

    return {
        "content_type": content_type,
        "content_label": CONTENT_LABELS[content_type],
        "confidence": round(confidence, 2),
        "reason": result.get(
            "reason",
            "Classification based on transcript."
        ),
        "classification_method": "llm"
    }


# --------------------------------------------------
# MAIN CLASSIFICATION FUNCTION
# --------------------------------------------------

def classify_content(
    title: str,
    transcript: str
) -> dict:

    if not transcript or not transcript.strip():

        return {
            "content_type": "general",
            "content_label": CONTENT_LABELS["general"],
            "confidence": 0.0,
            "reason": "Transcript is empty.",
            "classification_method": "fallback"
        }

    print("\n[Classifier] Trying rule-based classification...")

    rule_result = rule_based_classification(
        title,
        transcript
    )

    if rule_result["content_type"] != "uncertain":

        print(
            f"[Classifier] Classified using Python rules: "
            f"{rule_result['content_type']}"
        )

        return rule_result

    print(
        "[Classifier] Rules were inconclusive. "
        "Trying LLM classification..."
    )

    try:

        result = llm_classification(
            title,
            transcript
        )

        print(
            f"[Classifier] LLM classification: "
            f"{result['content_type']}"
        )

        return result

    except Exception as e:

        print(
            f"[Classifier Error] LLM classification failed: {e}"
        )

        return {
            "content_type": "general",
            "content_label": CONTENT_LABELS["general"],
            "confidence": 0.0,
            "reason": (
                "Both rule-based and LLM classification "
                "could not determine the content type."
            ),
            "classification_method": "fallback"
        }
