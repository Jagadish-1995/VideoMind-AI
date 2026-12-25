
import os
import hashlib
import traceback

import yt_dlp

from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv

from utils.audio_processor import process_input

from core.transcriber import (
    transcribe_all,
    assess_transcript_quality
)

from core.summarize import (
    summarize,
    generate_title
)

from core.content_classifier import (
    classify_content,
    CONTENT_LABELS
)

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
    extract_recommendations
)

from core.rag_engine import (
    build_rag_chain,
    ask_question
)


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

TRANSCRIPT_DIR = "outputs/transcripts"

os.makedirs(
    TRANSCRIPT_DIR,
    exist_ok=True
)

SUPPORTED_LANGUAGES = [
    "english",
    "hinglish",
    "auto"
]


# --------------------------------------------------
# VIDEO ID GENERATOR
# --------------------------------------------------

def get_video_id(source: str) -> str:

    source = source.strip()

    if source.startswith(("http://", "https://")):

        parsed = urlparse(source)

        hostname = (
            parsed.hostname or ""
        ).lower()

        if hostname == "youtu.be":

            video_id = (
                parsed.path.strip("/").split("/")[0]
            )

        elif (
            hostname == "youtube.com"
            or hostname.endswith(".youtube.com")
        ):

            video_id = parse_qs(
                parsed.query
            ).get("v", [""])[0]

            if not video_id:

                parts = parsed.path.strip("/").split("/")

                if (
                    len(parts) >= 2
                    and parts[0] in (
                        "shorts",
                        "embed",
                        "live"
                    )
                ):

                    video_id = parts[1]

        else:

            raise ValueError(
                "Unsupported video URL."
            )

        if not video_id:

            raise ValueError(
                "Could not extract YouTube video ID."
            )

        return video_id

    absolute_path = os.path.abspath(source)

    return hashlib.sha256(
        absolute_path.encode("utf-8")
    ).hexdigest()[:16]


# --------------------------------------------------
# SOURCE TITLE EXTRACTION
# --------------------------------------------------

def get_source_title(source: str) -> str:
    """
    Retrieve the original YouTube title without
    downloading the video again.

    For local files, use the filename.
    """

    if source.startswith(("http://", "https://")):

        try:

            options = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "noplaylist": True
            }

            with yt_dlp.YoutubeDL(options) as ydl:

                info = ydl.extract_info(
                    source,
                    download=False
                )

            title = info.get(
                "title",
                ""
            )

            if title:

                return title.strip()

        except Exception as e:

            print(
                f"[Warning] Could not retrieve YouTube title: {e}"
            )

        return "Unknown YouTube Video"

    return os.path.splitext(
        os.path.basename(source)
    )[0]


# --------------------------------------------------
# SAVE TRANSCRIPT
# --------------------------------------------------

def save_transcript(
    transcript: str,
    video_id: str
) -> str:

    os.makedirs(
        TRANSCRIPT_DIR,
        exist_ok=True
    )

    transcript_path = os.path.join(
        TRANSCRIPT_DIR,
        f"{video_id}_transcript.txt"
    )

    latest_path = os.path.join(
        TRANSCRIPT_DIR,
        "latest_transcript.txt"
    )

    with open(
        transcript_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(transcript)

    with open(
        latest_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(transcript)

    print(
        f"\nTranscript saved: {transcript_path}"
    )

    return transcript_path


# --------------------------------------------------
# SAFE EXTRACTION HELPER
# --------------------------------------------------

def safe_extraction(
    function,
    transcript: str,
    task_name: str
) -> str:
    """
    Prevent optional extraction failures from
    terminating the complete pipeline.
    """

    try:

        result = function(
            transcript
        )

        if not result or not str(result).strip():

            return (
                f"{task_name} returned an empty result."
            )

        return str(result).strip()

    except Exception as e:

        print(
            f"\n[Warning] {task_name} failed: {e}"
        )

        return (
            f"{task_name} unavailable. "
            "Please try again when the API is available."
        )


# --------------------------------------------------
# SAFE CLASSIFICATION FALLBACK
# --------------------------------------------------

def create_general_classification(
    reason: str
) -> dict:

    return {
        "content_type": "general",
        "content_label": CONTENT_LABELS["general"],
        "confidence": 0.0,
        "reason": reason,
        "classification_method": "fallback"
    }


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_pipeline(
    source: str,
    language: str = "english"
) -> dict:

    source = source.strip()

    language = language.lower().strip()

    if not source:

        raise ValueError(
            "Video URL or file path cannot be empty."
        )

    if language not in SUPPORTED_LANGUAGES:

        raise ValueError(
            "Language must be english, hinglish or auto."
        )

    video_id = get_video_id(
        source
    )

    print("\n" + "=" * 60)
    print("STARTING AI VIDEO ASSISTANT")
    print("=" * 60)

    print(
        f"\nVideo ID: {video_id}"
    )

    print(
        f"Selected Language: {language}"
    )

    # ------------------------------------------
    # SOURCE METADATA
    # ------------------------------------------

    print(
        "\nRetrieving source information..."
    )

    source_title = get_source_title(
        source
    )

    print(
        f"Original Video Title: {source_title}"
    )

    # ------------------------------------------
    # STEP 1: AUDIO PROCESSING
    # ------------------------------------------

    print(
        "\n[STEP 1/10] Processing audio..."
    )

    chunks = process_input(
        source
    )

    if not chunks:

        raise ValueError(
            "No audio chunks were generated."
        )

    print(
        f"Audio processing completed: {len(chunks)} chunks."
    )

    # ------------------------------------------
    # STEP 2: TRANSCRIPTION
    # ------------------------------------------

    print(
        "\n[STEP 2/10] Transcribing audio..."
    )

    transcript = transcribe_all(
        chunks,
        language
    )

    if not transcript or not transcript.strip():

        raise ValueError(
            "Transcription returned an empty result."
        )

    transcript = transcript.strip()

    transcript_path = save_transcript(
        transcript,
        video_id
    )

    print(
        "\nTranscription completed."
    )

    print(
        f"\nTranscript Preview:\n{transcript[:500]}"
    )

    # ------------------------------------------
    # TRANSCRIPT QUALITY ASSESSMENT
    # ------------------------------------------

    print(
        "\nAssessing transcript quality..."
    )

    quality = assess_transcript_quality(
        transcript
    )

    print(
        "\nTRANSCRIPT QUALITY"
    )

    print(
        f"Status     : {quality['status']}"
    )

    print(
        f"Word Count : {quality['word_count']}"
    )

    print(
        f"Reason     : {quality['reason']}"
    )

    transcript_review_required = (
        quality["status"] != "good"
    )

    if transcript_review_required:

        print(
            "\n[Warning] Transcript requires quality review."
        )

        print(
            "AI-generated results may be less reliable."
        )

    # ------------------------------------------
    # STEP 3: TITLE GENERATION
    # ------------------------------------------

    print(
        "\n[STEP 3/10] Generating title..."
    )

    try:

        generated_title = generate_title(
            transcript
        )

        generated_title = (
            generated_title.strip()
            if generated_title
            else ""
        )

        if not generated_title:

            raise ValueError(
                "Generated title is empty."
            )

        title = generated_title

        print(
            f"\nGenerated Title: {title}"
        )

    except Exception as e:

        print(
            f"\n[Warning] Title generation failed: {e}"
        )

        title = source_title

        print(
            f"Using original title: {title}"
        )

    # ------------------------------------------
    # STEP 4: CONTENT CLASSIFICATION
    # ------------------------------------------

    print(
        "\n[STEP 4/10] Detecting video content type..."
    )

    classification_title = (
        source_title
        if source_title != "Unknown YouTube Video"
        else title
    )

    try:

        if quality["status"] == "poor":

            classification = create_general_classification(
                "Transcript quality is too poor "
                "for reliable content classification."
            )

        else:

            classification = classify_content(
                title=classification_title,
                transcript=transcript
            )

    except Exception as e:

        print(
            f"\n[Warning] Classification failed: {e}"
        )

        classification = create_general_classification(
            "Content classification failed. "
            "General content selected as fallback."
        )

    content_type = classification["content_type"]

    print(
        "\nContent Classification:"
    )

    print(
        f"Type       : {content_type}"
    )

    print(
        f"Label      : {classification['content_label']}"
    )

    print(
        f"Confidence : {classification['confidence']:.2f}"
    )

    print(
        f"Reason     : {classification['reason']}"
    )

    # ------------------------------------------
    # STEP 5: CONTENT-SPECIFIC SUMMARY
    # ------------------------------------------

    print(
        "\n[STEP 5/10] Generating content-specific summary..."
    )

    try:

        summary = summarize(
            transcript,
            content_type=content_type
        )

        if not summary or not summary.strip():

            raise ValueError(
                "Summary returned empty output."
            )

        summary = summary.strip()

        print(
            f"\nSummary:\n{summary}"
        )

    except Exception as e:

        print(
            f"\n[Warning] Summary generation failed: {e}"
        )

        summary = (
            "Summary generation is currently unavailable. "
            "Please try again when the AI service is available."
        )

    # ------------------------------------------
    # STEP 6: CONDITIONAL EXTRACTION
    # ------------------------------------------

    action_items = "Not applicable."
    key_decisions = "Not applicable."
    questions = "Not applicable."

    recommendations = (
        "Recommendation extraction unavailable."
    )

    if content_type == "meeting":

        print(
            "\n[STEP 6/10] Meeting detected."
            "\nRunning meeting-specific extraction..."
        )

        print(
            "\nExtracting action items..."
        )

        action_items = safe_extraction(
            extract_action_items,
            transcript,
            "Action item extraction"
        )

        print(
            f"\nAction Items:\n{action_items}"
        )

        print(
            "\nExtracting key decisions..."
        )

        key_decisions = safe_extraction(
            extract_key_decisions,
            transcript,
            "Key decision extraction"
        )

        print(
            f"\nKey Decisions:\n{key_decisions}"
        )

        print(
            "\nExtracting unresolved questions..."
        )

        questions = safe_extraction(
            extract_questions,
            transcript,
            "Question extraction"
        )

        print(
            f"\nUnresolved Questions:\n{questions}"
        )

    else:

        print(
            f"\n[STEP 6/10] {content_type.upper()} content detected."
        )

        print(
            "Skipping meeting-specific extraction."
        )

    # Recommendations apply to all content types.
    print(
        "\nExtracting recommendations and insights..."
    )

    recommendations = safe_extraction(
        extract_recommendations,
        transcript,
        "Recommendation extraction"
    )

    print(
        f"\nRecommendations:\n{recommendations}"
    )

    # ------------------------------------------
    # STEP 7: BUILD VIDEO-SPECIFIC RAG
    # ------------------------------------------

    print(
        "\n[STEP 7/10] Building video-specific RAG system..."
    )

    rag_chain = None

    try:

        rag_chain = build_rag_chain(
            transcript,
            video_id
        )

        print(
            "\nRAG system ready."
        )

    except Exception as e:

        print(
            f"\n[Warning] RAG construction failed: {e}"
        )

        print(
            "The analysis results are still available."
        )

    # ------------------------------------------
    # STEP 8: PREPARE FINAL RESULTS
    # ------------------------------------------

    print(
        "\n[STEP 8/10] Preparing final results..."
    )

    result = {

        "video_id": video_id,

        "source_title": source_title,

        "title": title,

        "transcript": transcript,

        "transcript_path": transcript_path,

        "transcript_quality": quality,

        "transcript_review_required": (
            transcript_review_required
        ),

        "language": language,

        "content_type": content_type,

        "content_label": classification["content_label"],

        "classification_confidence": (
            classification["confidence"]
        ),

        "classification_reason": (
            classification["reason"]
        ),

        "classification_method": (
            classification.get(
                "classification_method",
                "unknown"
            )
        ),

        "summary": summary,

        "action_items": action_items,

        "key_decisions": key_decisions,

        "questions": questions,

        "recommendations": recommendations,

        "rag_chain": rag_chain

    }

    print(
        "\nAI Video Assistant pipeline completed."
    )

    return result


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

def display_results(
    result: dict
):

    print(
        "\n" + "=" * 70
    )

    print(
        "AI VIDEO ASSISTANT - FINAL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"\nVideo ID: {result['video_id']}"
    )

    print(
        f"\nOriginal Title:\n{result['source_title']}"
    )

    print(
        f"\nAI Generated Title:\n{result['title']}"
    )

    # ------------------------------------------
    # TRANSCRIPT QUALITY
    # ------------------------------------------

    print(
        "\n" + "-" * 50
    )

    print(
        "TRANSCRIPT QUALITY"
    )

    print(
        "-" * 50
    )

    quality = result["transcript_quality"]

    print(
        f"Status: {quality['status']}"
    )

    print(
        f"Word Count: {quality['word_count']}"
    )

    print(
        f"Reason: {quality['reason']}"
    )

    if result["transcript_review_required"]:

        print(
            "\nWarning: Review transcript before trusting "
            "AI-generated analysis."
        )

    # ------------------------------------------
    # CLASSIFICATION
    # ------------------------------------------

    print(
        "\n" + "-" * 50
    )

    print(
        "CONTENT CLASSIFICATION"
    )

    print(
        "-" * 50
    )

    print(
        f"Content Type: {result['content_label']}"
    )

    print(
        f"Confidence: {result['classification_confidence']:.2f}"
    )

    print(
        f"Reason: {result['classification_reason']}"
    )

    print(
        f"Method: {result['classification_method']}"
    )

    # ------------------------------------------
    # SUMMARY
    # ------------------------------------------

    print(
        "\n" + "-" * 50
    )

    print(
        "CONTENT SUMMARY"
    )

    print(
        "-" * 50
    )

    print(
        result["summary"]
    )

    # ------------------------------------------
    # MEETING ANALYSIS
    # ------------------------------------------

    if result["content_type"] == "meeting":

        print(
            "\n" + "-" * 50
        )

        print(
            "MEETING ANALYSIS"
        )

        print(
            "-" * 50
        )

        print(
            f"\nAction Items:\n{result['action_items']}"
        )

        print(
            f"\nKey Decisions:\n{result['key_decisions']}"
        )

        print(
            f"\nUnresolved Questions:\n{result['questions']}"
        )

    # ------------------------------------------
    # RECOMMENDATIONS
    # ------------------------------------------

    print(
        "\n" + "-" * 50
    )

    print(
        "RECOMMENDATIONS / INSIGHTS"
    )

    print(
        "-" * 50
    )

    print(
        result["recommendations"]
    )

    print(
        "\n" + "=" * 70
    )


# --------------------------------------------------
# RAG CHAT INTERFACE
# --------------------------------------------------

def start_chat(
    rag_chain
):

    if rag_chain is None:

        print(
            "\nRAG is unavailable. Chat cannot be started."
        )

        return

    print(
        "\n" + "=" * 60
    )

    print(
        "CHAT WITH YOUR VIDEO"
    )

    print(
        "Type 'exit' to end the conversation."
    )

    print(
        "=" * 60
    )

    while True:

        question = input(
            "\nYou: "
        ).strip()

        if question.lower() in (
            "exit",
            "quit",
            "q"
        ):

            print(
                "\nChat ended. Goodbye!"
            )

            break

        if not question:

            continue

        try:

            answer = ask_question(
                rag_chain,
                question
            )

            print(
                f"\nAssistant: {answer}"
            )

        except Exception as e:

            print(
                f"\nUnable to answer the question: {e}"
            )


# --------------------------------------------------
# CLI ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    print(
        "=" * 60
    )

    print(
        "WELCOME TO AI VIDEO ASSISTANT"
    )

    print(
        "=" * 60
    )

    source = input(
        "\nEnter YouTube URL or Local file path: "
    ).strip()

    language = input(
        "\nEnter Language (english/hinglish/auto): "
    ).strip().lower() or "english"

    try:

        result = run_pipeline(
            source=source,
            language=language
        )

        display_results(
            result
        )

        start_chat(
            result["rag_chain"]
        )

    except KeyboardInterrupt:

        print(
            "\n\nApplication interrupted by user."
        )

    except Exception as e:

        print(
            "\n" + "=" * 60
        )

        print(
            "PIPELINE FAILED"
        )

        print(
            "=" * 60
        )

        print(
            f"\nError: {e}"
        )

        traceback.print_exc()
