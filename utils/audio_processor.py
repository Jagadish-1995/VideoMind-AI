
import os
import yt_dlp

from pydub import AudioSegment


DOWNLOAD_DIR = "downloads"

os.makedirs(
    DOWNLOAD_DIR,
    exist_ok=True
)


# --------------------------------------------------
# AUDIO NORMALIZATION
# --------------------------------------------------

def normalize_audio(
    input_path: str
) -> str:

    audio = AudioSegment.from_file(
        input_path
    )

    audio = (
        audio
        .set_channels(1)
        .set_frame_rate(16000)
        .set_sample_width(2)
    )

    output_path = (
        os.path.splitext(input_path)[0]
        + "-normalized.wav"
    )

    audio.export(
        output_path,
        format="wav"
    )

    return output_path


# --------------------------------------------------
# DOWNLOAD YOUTUBE AUDIO
# --------------------------------------------------

def download_youtube_audio(
    url: str
) -> str:

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(id)s.%(ext)s"
    )

    ydl_opts = {

        "format": "bestaudio/best",

        "outtmpl": output_path,

        "remote_components": [
            "ejs:github"
        ],

        "js_runtimes": {
            "deno": {}
        },

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav"
            }
        ],

        "quiet": False,
        "noplaylist": True,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3

    }

    try:

        with yt_dlp.YoutubeDL(
            ydl_opts
        ) as ydl:

            info = ydl.extract_info(
                url,
                download=True
            )

            filename = ydl.prepare_filename(
                info
            )

            wav_path = (
                os.path.splitext(filename)[0]
                + ".wav"
            )

            if not os.path.exists(wav_path):

                raise FileNotFoundError(
                    f"Downloaded WAV not found: {wav_path}"
                )

            print(
                "Normalizing downloaded audio..."
            )

            normalized_path = normalize_audio(
                wav_path
            )

            return normalized_path

    except Exception as e:

        raise RuntimeError(
            f"YouTube audio download failed: {e}"
        ) from e


# --------------------------------------------------
# CONVERT LOCAL AUDIO / VIDEO
# --------------------------------------------------

def convert_to_wav(
    input_path: str
) -> str:

    if not os.path.exists(input_path):

        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    print(
        "Converting and normalizing local media..."
    )

    return normalize_audio(
        input_path
    )


# --------------------------------------------------
# AUDIO CHUNKING
# --------------------------------------------------

def chunk_audio(
    wav_path: str,
    chunk_seconds: int = 30
) -> list:

    audio = AudioSegment.from_wav(
        wav_path
    )

    chunk_ms = chunk_seconds * 1000

    chunks = []

    for i, start in enumerate(
        range(0, len(audio), chunk_ms)
    ):

        chunk = audio[
            start:start + chunk_ms
        ]

        chunk_path = (
            f"{wav_path}_chunk_{i + 1}.wav"
        )

        chunk.export(
            chunk_path,
            format="wav"
        )

        chunks.append(
            chunk_path
        )

    return chunks


# --------------------------------------------------
# PROCESS INPUT
# --------------------------------------------------

def process_input(
    source: str
) -> list:

    if source.startswith(
        ("http://", "https://")
    ):

        print(
            "Detected YouTube URL. Downloading audio..."
        )

        wav_path = download_youtube_audio(
            source
        )

    else:

        print(
            "Detected local file. Converting to WAV..."
        )

        wav_path = convert_to_wav(
            source
        )

    print(
        "Chunking audio..."
    )

    chunks = chunk_audio(
        wav_path,
        chunk_seconds=30
    )

    print(
        f"Audio ready - {len(chunks)} chunks created."
    )

    for i, chunk_path in enumerate(chunks):

        chunk = AudioSegment.from_wav(
            chunk_path
        )

        print(
            f"Chunk {i + 1}: "
            f"{len(chunk) / 1000:.2f} seconds"
        )

    return chunks
