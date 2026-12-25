# VideoMind AI – Intelligent Video Analysis Assistant

VideoMind AI is an AI-powered video analysis assistant that transforms YouTube videos and local audio/video files into searchable knowledge.

It combines speech-to-text transcription, Large Language Models (LLMs), content classification, intelligent summarization, information extraction, and Retrieval-Augmented Generation (RAG) to help users understand and interact with video content.

## Key Features

- **YouTube Video Analysis:** Process videos directly using YouTube URLs.
- **Local File Upload:** Upload audio and video files for analysis.
- **Speech-to-Text:** Transcribe audio using OpenAI Whisper and Sarvam AI.
- **Multiple Language Modes:** English, Hinglish, and automatic transcription modes.
- **AI Summarization:** Generate meaningful summaries based on video content.
- **Content Classification:** Identify content categories such as educational videos, meetings, podcasts, news, vlogs, and entertainment.
- **Key Insights Extraction:** Extract important points, decisions, recommendations, questions, and action items.
- **RAG-Based Q&A:** Ask questions about video content and receive context-grounded answers.
- **Interactive Dashboard:** Explore analysis results through a Streamlit interface.

## Technology Stack

| Category             | Technologies                      |
| -------------------- | --------------------------------- |
| Programming Language | Python                            |
| Frontend             | Streamlit                         |
| LLM Integration      | Groq API                          |
| Speech Recognition   | OpenAI Whisper, Sarvam AI         |
| Framework            | LangChain                         |
| Vector Database      | ChromaDB                          |
| Embeddings           | HuggingFace Sentence Transformers |
| Video Processing     | yt-dlp                            |
| Audio Processing     | FFmpeg                            |
| Data Processing      | Python                            |

## System Architecture

```text
             User Input
                 |
       +---------+---------+
       |                   |
   YouTube URL         Local Upload
       |                   |
       +---------+---------+
                 |
          Audio Extraction
                 |
          Audio Processing
        (Normalize & Chunk)
                 |
          Speech-to-Text
       (Whisper / Sarvam AI)
                 |
          Transcript
                 |
       +---------+----------+
       |         |          |
   Summary   Content     Information
   Generation Classification Extraction
       |
   Transcript Chunking
       |
   HuggingFace Embeddings
       |
    ChromaDB Vector Store
       |
   RAG-Based Question Answering
       |
    Interactive Streamlit UI
```

## Project Structure

```text
VideoMind-AI/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── test.py
│
├── core/
│   ├── content_classifier.py
│   ├── extractor.py
│   ├── llm_factory.py
│   ├── rag_engine.py
│   ├── summarize.py
│   ├── transcriber.py
│   └── vector_store.py
│
├── utils/
│   └── audio_processor.py
│
├── downloads/
├── uploads/
├── outputs/
└── vector_db/
```

_Generated folders such as uploads, outputs, downloads, and vector_db are created or used locally and are excluded from Git._

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Jagadish-1995/VideoMind-AI.git
cd VideoMind-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
SARVAM_API_KEY=your_sarvam_api_key
```

Add valid API credentials from the respective providers. Never upload your actual `.env` file to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## How to Use

1. Launch VideoMind AI.
2. Provide a YouTube URL or upload an audio/video file.
3. Select the transcription language mode.
4. Start the analysis.
5. Review the generated transcript, summary, and insights.
6. Ask questions about the video using the RAG-powered assistant.

## AI and RAG Workflow

VideoMind AI uses Retrieval-Augmented Generation to make video transcripts searchable.

1. The transcript is divided into smaller text chunks.
2. HuggingFace embeddings convert text chunks into vector representations.
3. ChromaDB stores the vectors.
4. A retriever searches for relevant transcript sections based on the user's question.
5. The retrieved context is passed to the LLM to generate an answer.

This approach helps the assistant answer questions using the actual video content rather than relying only on general model knowledge.

## Environment and API Requirements

The application uses external AI services for LLM inference and speech recognition.

API availability, model access, and usage quotas depend on the respective providers. If a provider's daily or rate limit is reached, some AI-powered features may temporarily become unavailable until access is restored.

## Future Enhancements

- Improved multilingual transcription, including Odia support.
- Support for additional video platforms.
- Speaker identification and diarization.
- Timestamp-based transcript navigation.
- Exportable PDF analysis reports.
- More robust LLM provider fallback.
- Improved deployment and scalability.

## Author

**Jagadish Mahapatra**

MCA Graduate | AI/ML & Generative AI Enthusiast

- GitHub: https://github.com/Jagadish-1995
- LinkedIn: https://www.linkedin.com/in/jagadish-mahapatra-563a6016a

---

**VideoMind AI – Turn Videos into Searchable Knowledge.**
