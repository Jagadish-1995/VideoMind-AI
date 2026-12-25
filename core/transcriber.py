
import os
import re
import requests
import whisper

from collections import Counter
from dotenv import load_dotenv

load_dotenv()


# ==================================================
# CONFIGURATION
# ==================================================

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

SARVAM_MODEL = "saaras:v4"

SARVAM_API_URL = "https://api.sarvam.ai/speech-to-text"

_whisper_model = None


# ==================================================
# WHISPER MODEL LOADING
# ==================================================

def load_model():

    global _whisper_model

    if _whisper_model is None:

        print(f"Loading Whisper model: {WHISPER_MODEL}...")

        _whisper_model = whisper.load_model(
            WHISPER_MODEL
        )

        print("Whisper model loaded successfully.")

    return _whisper_model


# ==================================================
# WHISPER TRANSCRIPTION
# ==================================================

def transcribe_chunk_whisper(
    chunk_path: str,
    language: str = "auto"
) -> dict:

    if not os.path.exists(chunk_path):
        raise FileNotFoundError(
            f"Audio chunk not found: {chunk_path}"
        )

    model = load_model()

    language = language.lower().strip()

    print(f"Whisper transcription mode: {language}")

    options = {
        "task": "transcribe",
        "fp16": False,
        "verbose": False,
        "condition_on_previous_text": False
    }

    if language == "english":
        options["language"] = "en"

    elif language == "auto":
        options["language"] = None

    else:
        raise ValueError(
            "Whisper supports english or auto."
        )

    result = model.transcribe(
        chunk_path,
        **options
    )

    transcript = result.get("text", "").strip()

    detected_language = result.get(
        "language",
        "unknown"
    )

    return {
        "text": transcript,
        "detected_language": detected_language
    }


# ==================================================
# SARVAM TRANSCRIPTION
# ==================================================

def transcribe_chunk_sarvam(
    chunk_path: str
) -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is missing in .env."
        )

    if not os.path.exists(chunk_path):
        raise FileNotFoundError(
            f"Audio chunk not found: {chunk_path}"
        )

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    data = {
        "model": SARVAM_MODEL,
        "mode": "codemix",
        "language_code": "hi-IN"
    }

    with open(chunk_path, "rb") as audio_file:

        files = {
            "file": (
                os.path.basename(chunk_path),
                audio_file,
                "audio/wav"
            )
        }

        response = requests.post(
            SARVAM_API_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=300
        )

    if not response.ok:

        print("Sarvam API Error:", response.status_code)
        print("Details:", response.text)

        response.raise_for_status()

    result = response.json()

    transcript = result.get("transcript", "")

    return transcript.strip()


# ==================================================
# TRANSCRIPTION ROUTER
# ==================================================

def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> dict:

    language = language.lower().strip()

    if language in ["english", "auto"]:

        return transcribe_chunk_whisper(
            chunk_path,
            language
        )

    if language == "hinglish":

        transcript = transcribe_chunk_sarvam(
            chunk_path
        )

        return {
            "text": transcript,
            "detected_language": "hi-IN/codemix"
        }

    raise ValueError(
        "Choose english, hinglish or auto."
    )


# ==================================================
# TRANSCRIBE ALL CHUNKS
# ==================================================

def transcribe_all(
    chunks: list,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    supported_languages = [
        "english",
        "hinglish",
        "auto"
    ]

    if language not in supported_languages:
        raise ValueError(
            "Language must be english, hinglish or auto."
        )

    if not chunks:
        raise ValueError(
            "No audio chunks provided."
        )

    engine = (
        "Sarvam AI"
        if language == "hinglish"
        else "Whisper"
    )

    print(f"\nUsing {engine} for transcription.")

    full_transcript = []

    detected_languages = []

    for index, chunk_path in enumerate(chunks):

        print(
            f"\nTranscribing chunk "
            f"{index + 1}/{len(chunks)}..."
        )

        result = transcribe_chunk(
            chunk_path,
            language
        )

        text = result.get("text", "").strip()

        detected = result.get(
            "detected_language",
            "unknown"
        )

        detected_languages.append(detected)

        if text:
            full_transcript.append(text)

        print("Detected language:", detected)
        print("Words transcribed:", len(text.split()))

    final_transcript = " ".join(
        full_transcript
    ).strip()

    print("\nTranscription completed.")

    if language == "auto":

        language_counts = Counter(
            detected_languages
        )

        print("\nLanguage detection summary:")

        for lang, count in language_counts.items():

            print(
                f"{lang}: {count} chunk(s)"
            )

        if language_counts:

            most_common_language = (
                language_counts.most_common(1)[0][0]
            )

            print(
                "\nMost frequently detected language:",
                most_common_language
            )

    return final_transcript


# ==================================================
# TRANSCRIPT QUALITY ASSESSMENT
# ==================================================

def assess_transcript_quality(
    transcript: str
) -> dict:

    if not transcript or not transcript.strip():

        return {
            "status": "poor",
            "word_count": 0,
            "unique_ratio": 0,
            "reason": "Transcript is empty."
        }

    cleaned_text = transcript.strip()

    words = re.findall(
        r"\b[\w']+\b",
        cleaned_text.lower()
    )

    word_count = len(words)

    if word_count < 10:

        return {
            "status": "poor",
            "word_count": word_count,
            "unique_ratio": 0,
            "reason": "Very little transcribed content."
        }

    unique_words = len(set(words))

    unique_ratio = unique_words / word_count

    # Check consecutive repeated words.
    consecutive_repeats = sum(
        1
        for i in range(1, word_count)
        if words[i] == words[i - 1]
    )

    consecutive_repeat_ratio = (
        consecutive_repeats / word_count
    )

    # Check whether the transcript contains
    # meaningful sentence boundaries.
    sentence_count = len(
        re.findall(r"[.!?]+", cleaned_text)
    )

    # Detect suspiciously low vocabulary diversity.
    if unique_ratio < 0.15:

        return {
            "status": "poor",
            "word_count": word_count,
            "unique_ratio": round(unique_ratio, 3),
            "reason": (
                "Extremely repetitive transcript. "
                "Transcription may be unreliable."
            )
        }

    if consecutive_repeat_ratio > 0.25:

        return {
            "status": "review",
            "word_count": word_count,
            "unique_ratio": round(unique_ratio, 3),
            "reason": (
                "Frequent consecutive word repetitions detected."
            )
        }

    if word_count < 30:

        return {
            "status": "review",
            "word_count": word_count,
            "unique_ratio": round(unique_ratio, 3),
            "reason": (
                "Transcript is relatively short. "
                "Check whether important speech was missed."
            )
        }

    if sentence_count == 0:

        return {
            "status": "review",
            "word_count": word_count,
            "unique_ratio": round(unique_ratio, 3),
            "reason": (
                "No sentence boundaries detected. "
                "Manual review is recommended."
            )
        }

    return {
        "status": "good",
        "word_count": word_count,
        "unique_ratio": round(unique_ratio, 3),
        "reason": (
            "Basic automatic quality checks passed. "
            "This does not guarantee transcription accuracy."
        )
    }
