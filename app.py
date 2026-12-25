import os
import uuid
import html
import streamlit as st

from main import run_pipeline
from core.rag_engine import ask_question


# ---------------------------------------------------------------------
# Page setup and session state
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="VideoMind AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULTS = {
    "theme": "Dark",
    "result": None,
    "chat": [],
    "last_error": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

dark = st.session_state.theme == "Dark"

palette = {
    "bg": "#090B16" if dark else "#F3F5FF",
    "panel": "#11152A" if dark else "#FFFFFF",
    "panel_alt": "#171C35" if dark else "#E9EDFF",
    "text": "#F4F6FF" if dark else "#171A32",
    "muted": "#A5AEC8" if dark else "#68708E",
    "border": "rgba(164,176,255,.17)" if dark else "rgba(65,78,145,.16)",
    "input": "#0D1225" if dark else "#FFFFFF",
}


# ---------------------------------------------------------------------
# Global visual system
# ---------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {{
  --vm-bg: {palette['bg']};
  --vm-panel: {palette['panel']};
  --vm-panel-alt: {palette['panel_alt']};
  --vm-text: {palette['text']};
  --vm-muted: {palette['muted']};
  --vm-border: {palette['border']};
  --vm-input: {palette['input']};
  --vm-purple: #9565FF;
  --vm-blue: #477BFF;
  --vm-cyan: #37D8EE;
}}

html, body, [data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(ellipse at 8% 0%, rgba(124,58,237,.16), transparent 32%),
    radial-gradient(ellipse at 96% 8%, rgba(34,211,238,.10), transparent 28%),
    var(--vm-bg) !important;
  color: var(--vm-text) !important;
  font-family: 'DM Sans', sans-serif !important;
}}

[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stToolbar"] {{ right: 1rem; }}

.block-container {{
  max-width: 1320px;
  padding: 1.7rem 2.2rem 3.2rem;
}}

h1, h2, h3, h4 {{
  font-family: 'Space Grotesk', sans-serif !important;
  color: var(--vm-text) !important;
  letter-spacing: -.035em;
}}

p, li, label, [data-testid="stMarkdownContainer"] {{
  color: var(--vm-text);
}}

small, [data-testid="stCaptionContainer"] {{
  color: var(--vm-muted) !important;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #171832 0%, #0D1124 100%);
  border-right: 1px solid rgba(155,114,255,.20);
}}

[data-testid="stSidebar"] * {{ color: #F4F6FF; }}

[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
  color: #AEB8D4 !important;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: .08em;
  text-transform: uppercase;
}}

[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {{
  gap: .45rem;
}}

/* Brand and hero */
.vm-brand {{
  display: flex;
  align-items: center;
  gap: 11px;
  min-height: 42px;
  margin: 0 0 22px;
  font-family: 'Space Grotesk', sans-serif;
  font-size: 19px;
  font-weight: 700;
  color: var(--vm-text);
}}

.vm-logo {{
  display: grid;
  place-items: center;
  flex: 0 0 40px;
  width: 40px;
  height: 40px;
  border-radius: 13px;
  color: #fff;
  background: linear-gradient(135deg, #7C3AED, #477BFF 58%, #22D3EE);
  box-shadow: 0 8px 26px rgba(98,80,216,.35);
  font-size: 19px;
}}

.vm-pill {{
  display: inline-flex;
  align-items: center;
  white-space: nowrap;
  border: 1px solid rgba(55,216,238,.32);
  color: #75E7F5;
  background: rgba(34,211,238,.08);
  border-radius: 999px;
  padding: 7px 12px;
  font-size: 9px;
  font-weight: 800;
  letter-spacing: .11em;
  text-transform: uppercase;
}}

.vm-hero {{
  position: relative;
  overflow: hidden;
  border: 1px solid var(--vm-border);
  border-radius: 24px;
  padding: clamp(26px, 4vw, 46px);
  margin: 8px 0 30px;
  background: linear-gradient(115deg, rgba(105,65,197,.20), rgba(26,105,166,.10) 62%, var(--vm-panel));
  box-shadow: 0 18px 55px rgba(0,0,0,.16);
}}

.vm-hero:after {{
  content: '';
  position: absolute;
  width: 290px;
  height: 290px;
  right: -100px;
  top: -155px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(55,216,238,.17), transparent 68%);
  pointer-events: none;
}}

.vm-eyebrow {{
  color: #B6A0FF;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .16em;
  text-transform: uppercase;
  margin-bottom: 12px;
}}

.vm-title {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(34px, 4.5vw, 56px);
  font-weight: 700;
  line-height: 1.04;
  letter-spacing: -.06em;
  color: var(--vm-text);
  margin: 0 0 14px;
}}

.vm-gradient {{
  background: linear-gradient(95deg, #C4A7FF, #819CFF, #55E5F5);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}}

.vm-subtitle {{
  max-width: 690px;
  color: var(--vm-muted);
  font-size: 14px;
  line-height: 1.75;
}}

.vm-section-label {{
  color: var(--vm-muted);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .15em;
  text-transform: uppercase;
  margin: 4px 0 13px;
}}

.vm-panel {{
  height: 100%;
  border: 1px solid var(--vm-border);
  border-radius: 18px;
  padding: 20px;
  background: var(--vm-panel);
  box-shadow: 0 12px 34px rgba(0,0,0,.12);
}}

.vm-panel-title {{
  color: var(--vm-text);
  font-family: 'Space Grotesk', sans-serif;
  font-size: 18px;
  font-weight: 700;
  margin-bottom: 5px;
}}

.vm-muted {{ color: var(--vm-muted); }}

.vm-feature {{
  min-height: 126px;
  height: 100%;
  border: 1px solid var(--vm-border);
  border-radius: 16px;
  padding: 17px;
  background: var(--vm-panel);
  transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
}}

.vm-feature:hover {{
  transform: translateY(-3px);
  border-color: rgba(55,216,238,.55);
  box-shadow: 0 12px 28px rgba(71,123,255,.12);
}}

.vm-feature-icon {{
  display: grid;
  place-items: center;
  width: 35px;
  height: 35px;
  border-radius: 11px;
  margin-bottom: 12px;
  color: #D8CEFF;
  background: linear-gradient(135deg, rgba(149,101,255,.24), rgba(55,216,238,.12));
  font-size: 17px;
}}

.vm-feature-title {{ font-size: 13px; font-weight: 700; margin-bottom: 5px; }}
.vm-feature-copy {{ color: var(--vm-muted); font-size: 11px; line-height: 1.5; }}

.vm-insight-row {{
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 13px 0;
  border-top: 1px solid var(--vm-border);
}}

.vm-insight-icon {{
  flex: 0 0 26px;
  color: #9AABFF;
  font-size: 17px;
  text-align: center;
}}

.vm-insight-title {{ font-size: 12px; font-weight: 700; }}
.vm-insight-copy {{ color: var(--vm-muted); font-size: 11px; margin-top: 3px; }}

.vm-result-heading {{
  border: 1px solid var(--vm-border);
  border-radius: 17px;
  padding: 20px 22px;
  background: linear-gradient(110deg, rgba(105,65,197,.14), var(--vm-panel) 65%);
}}

.vm-footer {{
  text-align: center;
  color: var(--vm-muted);
  font-size: 10px;
  line-height: 1.7;
  border-top: 1px solid var(--vm-border);
  margin-top: 38px;
  padding: 20px 0 0;
}}

/* Consistent Streamlit controls */
.stTextInput input, .stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div {{
  background: var(--vm-input) !important;
  color: var(--vm-text) !important;
  border: 1px solid var(--vm-border) !important;
  border-radius: 11px !important;
  min-height: 43px;
}}

.stTextArea textarea {{ min-height: 170px; line-height: 1.65; }}

[data-testid="stFileUploader"] section {{
  background: var(--vm-input) !important;
  border: 1px dashed rgba(149,101,255,.55) !important;
  border-radius: 14px !important;
  padding: 18px !important;
}}

.stButton > button, .stDownloadButton > button {{
  min-height: 42px;
  border-radius: 11px !important;
  border: 1px solid var(--vm-border) !important;
  font-weight: 700 !important;
  transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease !important;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
  transform: translateY(-2px);
  border-color: #55DDF5 !important;
  box-shadow: 0 8px 22px rgba(55,216,238,.12) !important;
}}

.stButton > button[kind="primary"] {{
  color: white !important;
  border: 0 !important;
  background: linear-gradient(100deg, #7C3AED, #4F68F5 58%, #0891B2) !important;
  box-shadow: 0 8px 22px rgba(99,102,241,.24) !important;
}}

[data-testid="stTabs"] [role="tablist"] {{
  gap: 8px;
  border-bottom: 1px solid var(--vm-border);
}}

[data-testid="stTabs"] button[aria-selected="true"] {{
  color: #BDA8FF !important;
  border-bottom-color: #55DDF5 !important;
}}

[data-testid="stExpander"] {{
  border: 1px solid var(--vm-border) !important;
  border-radius: 13px !important;
  background: var(--vm-panel) !important;
  overflow: hidden;
}}

[data-testid="stChatMessage"] {{
  border: 1px solid var(--vm-border);
  border-radius: 14px;
  background: var(--vm-panel);
}}

[data-testid="stMetric"] {{
  min-height: 100px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  background: var(--vm-panel) !important;
  border: 1px solid var(--vm-border) !important;
  border-radius: 14px !important;
  padding: 15px !important;
}}

[data-testid="stMetric"] label, [data-testid="stMetricValue"] {{
  color: var(--vm-text) !important;
}}

[data-testid="stMetricLabel"] {{ font-size: 11px !important; }}
[data-testid="stMetricValue"] {{ font-family: 'Space Grotesk',sans-serif; }}

div[data-testid="stStatusWidget"] {{
  border: 1px solid var(--vm-border);
  border-radius: 14px;
  background: var(--vm-panel);
}}

hr {{ border-color: var(--vm-border) !important; }}

/* Keep columns visually aligned and avoid excessive vertical gaps */
[data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
[data-testid="column"] {{ min-width: 0; }}
div[data-testid="stVerticalBlock"] > div {{ min-width: 0; }}

@media (max-width: 900px) {{
  .block-container {{ padding: 1rem 1rem 2.5rem; }}
  .vm-pill {{ display: none; }}
  .vm-hero {{ padding: 25px 22px; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def safe(value, fallback="Not available"):
    if value is None or value == "":
        return fallback

    if isinstance(value, (list, tuple)):
        return "\n".join(f"• {item}" for item in value) if value else fallback

    return str(value)


def feature(icon, title, copy):
    st.markdown(
        f"""
        <div class="vm-feature">
          <div class="vm-feature-icon">{icon}</div>
          <div class="vm-feature-title">{title}</div>
          <div class="vm-feature-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def save_upload(upload):
    os.makedirs("uploads", exist_ok=True)

    extension = os.path.splitext(upload.name)[1].lower()
    path = os.path.join("uploads", f"{uuid.uuid4().hex}{extension}")

    with open(path, "wb") as file:
        file.write(upload.getbuffer())

    return os.path.abspath(path)


def run_existing_pipeline(source, language):
    # Keep all processing in the existing backend.
    return run_pipeline(source=source, language=language)


def render_brand():
    st.markdown(
        """
        <div class="vm-brand">
          <div class="vm-logo">✦</div>
          <div>VideoMind <span class="vm-gradient">AI</span></div>
          <span style="margin-left:auto" class="vm-pill">
            Intelligent video workspace
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        '<div class="vm-footer">VIDEOMIND AI · VIDEO INTELLIGENCE STUDIO<br>'
        'Built to turn watching into understanding.</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="vm-brand">
          <div class="vm-logo">✦</div>
          <div>VideoMind AI
            <div style="font-size:9px;letter-spacing:.14em;color:#9CA9CA">
              VIDEO INTELLIGENCE
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Workspace")

    page = st.radio(
        "Navigate",
        ["Studio", "My analysis", "About"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("#### Appearance")

    theme_choice = st.radio(
        "Theme",
        ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )

    if theme_choice != st.session_state.theme:
        st.session_state.theme = theme_choice
        st.rerun()

    st.divider()
    st.caption("POWERED BY")
    st.caption("Whisper · Sarvam AI · Groq")
    st.caption("ChromaDB · LangChain")

    if st.session_state.result:
        if st.button("＋  New analysis", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat = []
            st.session_state.last_error = None
            st.rerun()


# ---------------------------------------------------------------------
# Main pages
# ---------------------------------------------------------------------
render_brand()

if page == "Studio":

    st.markdown(
        """
        <section class="vm-hero">
          <div class="vm-eyebrow">YOUR PERSONAL VIDEO INTELLIGENCE STUDIO</div>
          <div class="vm-title">Watch less.<br>
            <span class="vm-gradient">Understand more.</span>
          </div>
          <div class="vm-subtitle">
            Turn long videos into clear summaries, searchable transcripts and
            meaningful answers. Bring a video in and let your ideas take shape.
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="vm-section-label">THE WORKFLOW</div>',
        unsafe_allow_html=True,
    )

    workflow = st.columns(4, gap="medium")

    workflow_items = [
        ("↗", "Bring your video", "Paste a YouTube link or drop a media file."),
        ("◉", "Transcribe", "Convert speech into a searchable transcript."),
        ("✧", "Discover insights", "Extract summaries, decisions and key ideas."),
        ("⌕", "Ask anything", "Chat with the knowledge inside your video."),
    ]

    for column, item in zip(workflow, workflow_items):
        with column:
            feature(*item)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    input_col, benefits_col = st.columns([1.55, 1], gap="large")

    with input_col:
        st.markdown(
            '<div class="vm-section-label">01 / ADD YOUR CONTENT</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            mode = st.segmented_control(
                "Input source",
                ["YouTube link", "Upload a file"],
                default="YouTube link",
                label_visibility="collapsed",
            )

            upload = None
            source_text = ""

            if mode == "Upload a file":
                upload = st.file_uploader(
                    "Drop your audio or video here",
                    type=["mp3", "wav", "m4a", "mp4", "mov", "mkv", "webm"],
                    help="MP3, WAV, M4A, MP4, MOV, MKV and WEBM",
                )

                if upload:
                    st.success(f"Ready to analyse: {upload.name}")

            else:
                source_text = st.text_input(
                    "YouTube URL",
                    placeholder="Paste your YouTube video URL",
                )

            st.markdown(
                '<div class="vm-muted" style="font-size:11px;margin:5px 0 8px">'
                'Choose the spoken language for the transcription route.</div>',
                unsafe_allow_html=True,
            )

            language_label = st.selectbox(
                "Transcription language",
                ["English", "Hinglish", "Auto detect"],
                label_visibility="collapsed",
            )

            language = {
                "English": "english",
                "Hinglish": "hinglish",
                "Auto detect": "auto",
            }[language_label]

            analyse = st.button(
                "✦  Analyse my video",
                type="primary",
                use_container_width=True,
            )

    with benefits_col:
        st.markdown(
            '<div class="vm-section-label">02 / WHAT YOU GET</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                """
                <div class="vm-panel-title">One video. Many insights.</div>
                <div class="vm-muted" style="font-size:12px;line-height:1.6;margin-bottom:13px">
                  Everything organised in one focused workspace.
                </div>
                """,
                unsafe_allow_html=True,
            )

            benefits = [
                ("▤", "Smart summary", "Understand the big picture"),
                ("⌘", "Transcript library", "Read, search and download"),
                ("◇", "Actionable insights", "Decisions, questions and advice"),
                ("✧", "Grounded video chat", "Ask questions about the content"),
            ]

            for icon, title, description in benefits:
                st.markdown(
                    f"""
                    <div class="vm-insight-row">
                      <div class="vm-insight-icon">{icon}</div>
                      <div>
                        <div class="vm-insight-title">{title}</div>
                        <div class="vm-insight-copy">{description}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # -----------------------------------------------------------------
    # Analysis action
    # -----------------------------------------------------------------
    if analyse:

        if mode == "YouTube link" and not source_text.strip():
            st.warning("Paste a YouTube URL to continue.")

        elif mode == "Upload a file" and upload is None:
            st.warning("Choose an audio or video file to continue.")

        else:
            try:
                source = save_upload(upload) if upload else source_text.strip()

                st.session_state.result = None
                st.session_state.chat = []

                with st.status(
                    "Preparing your video workspace…",
                    expanded=True,
                ) as status:

                    st.write("Preparing media input…")
                    st.write("Running transcription and analysis…")

                    result = run_existing_pipeline(source, language)

                    if not isinstance(result, dict):
                        raise TypeError(
                            "run_pipeline() must return a result dictionary."
                        )

                    st.write("Preparing your video knowledge workspace…")

                    st.session_state.result = result

                    status.update(
                        label="Your video analysis is ready",
                        state="complete",
                        expanded=False,
                    )

                st.toast(
                    "Analysis complete — your workspace is ready.",
                    icon="✨",
                )

                st.rerun()

            except Exception as exc:
                st.session_state.last_error = str(exc)

                st.error(f"Analysis could not be completed: {exc}")

                if "429" in str(exc) or "rate limit" in str(exc).lower():
                    st.info(
                        "The frontend is running, but the AI provider has reached "
                        "its API quota. Try again after the quota resets."
                    )

                with st.expander("Technical error details"):
                    st.code(str(exc))

    # -----------------------------------------------------------------
    # Results workspace
    # -----------------------------------------------------------------
    result = st.session_state.result

    if result:

        st.divider()

        st.markdown(
            '<div class="vm-section-label">03 / YOUR VIDEO WORKSPACE</div>',
            unsafe_allow_html=True,
        )

        title = safe(
            result.get("title")
            or result.get("generated_title")
            or result.get("original_title"),
            "Video analysis",
        )

        transcript = safe(result.get("transcript"), "")

        summary = safe(
            result.get("summary") or result.get("content_summary"),
            "Summary unavailable.",
        )

        video_id = safe(result.get("video_id"), "—")

        st.markdown(
            f"""
            <div class="vm-result-heading">
              <div class="vm-eyebrow">CURRENT ANALYSIS</div>
              <div style="font-family:'Space Grotesk';font-size:clamp(18px,2vw,23px);
                          font-weight:700;line-height:1.35;overflow-wrap:anywhere">
                {html.escape(title)}
              </div>
              <div class="vm-muted" style="font-size:11px;margin-top:7px">
                Video ID · {html.escape(video_id)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        quality = result.get("transcript_quality", {})

        quality_status = (
            quality.get("status", "Not assessed")
            if isinstance(quality, dict)
            else "Not assessed"
        )

        metric_cols = st.columns(4, gap="medium")

        metric_cols[0].metric(
            "Transcript words",
            f"{len(transcript.split()):,}",
        )

        metric_cols[1].metric(
            "Video ID",
            video_id[:12],
        )

        metric_cols[2].metric(
            "Transcript check",
            str(quality_status).title(),
        )

        metric_cols[3].metric(
            "Knowledge base",
            "Ready" if result.get("rag_chain") else "Unavailable",
        )

        summary_tab, transcript_tab, insights_tab, chat_tab = st.tabs(
            [
                "✧  Overview",
                "▤  Transcript",
                "◇  Insights",
                "⌕  Ask your video",
            ]
        )

        # -------------------------------------------------------------
        # Overview tab
        # -------------------------------------------------------------
        with summary_tab:

            st.markdown("### The big picture")

            with st.container(border=True):
                st.markdown(
                    f'<div style="line-height:1.8;white-space:pre-wrap;overflow-wrap:anywhere">'
                    f'{html.escape(summary)}</div>',
                    unsafe_allow_html=True,
                )

            download_cols = st.columns(2, gap="medium")

            download_cols[0].download_button(
                "↓  Download summary",
                summary,
                "videomind_summary.txt",
                "text/plain",
                use_container_width=True,
            )

            download_cols[1].download_button(
                "↓  Download transcript",
                transcript,
                "videomind_transcript.txt",
                "text/plain",
                use_container_width=True,
            )

        # -------------------------------------------------------------
        # Transcript tab
        # -------------------------------------------------------------
        with transcript_tab:

            st.markdown("### Full transcript")

            st.caption(
                "This transcript is the source used by the video knowledge assistant."
            )

            st.text_area(
                "Transcript",
                transcript,
                height=430,
                label_visibility="collapsed",
            )

            st.download_button(
                "↓  Download transcript .txt",
                transcript,
                "videomind_transcript.txt",
                "text/plain",
            )

        # -------------------------------------------------------------
        # Insights tab
        # -------------------------------------------------------------
        with insights_tab:

            st.markdown("### What matters in this video")

            insight_data = [
                ("◈", "Action items", result.get("action_items")),
                ("◇", "Key decisions", result.get("key_decisions")),
                (
                    "?",
                    "Open questions",
                    result.get("questions")
                    or result.get("unresolved_questions"),
                ),
                ("✧", "Recommendations", result.get("recommendations")),
            ]

            insight_rows = [
                st.columns(2, gap="medium"),
                st.columns(2, gap="medium"),
            ]

            for index, (icon, heading, value) in enumerate(insight_data):

                with insight_rows[index // 2][index % 2]:

                    with st.expander(
                        f"{icon}  {heading}",
                        expanded=True,
                    ):
                        st.write(
                            safe(
                                value,
                                f"No {heading.lower()} returned.",
                            )
                        )

            if result.get("content_type"):
                st.caption(
                    f"Detected content type: {result['content_type']}"
                )

        # -------------------------------------------------------------
        # Chat tab - UPDATED
        # -------------------------------------------------------------
        with chat_tab:

            st.markdown("### Talk to your video")

            st.caption(
                "Ask questions about ideas, people, facts or details "
                "in the current video."
            )

            rag_chain = result.get("rag_chain")

            if not rag_chain:

                st.warning(
                    "The video Q&A chain was not created. "
                    "Check the backend logs."
                )

            else:

                # Display the complete conversation first.
                for message in st.session_state.chat:

                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

                # Clear chat button.
                if st.session_state.chat:

                    if st.button(
                        "Clear chat",
                        key="clear_video_chat",
                    ):
                        st.session_state.chat = []
                        st.rerun()

                # Question input is deliberately the final chat element.
                question = st.chat_input(
                    "Ask something about this video…",
                    key="video_chat_input",
                )

                if question and question.strip():

                    question = question.strip()

                    # Save user question.
                    st.session_state.chat.append(
                        {
                            "role": "user",
                            "content": question,
                        }
                    )

                    try:

                        with st.spinner(
                            "Searching the video knowledge…"
                        ):
                            answer = str(
                                ask_question(
                                    rag_chain,
                                    question,
                                )
                            )

                    except Exception as exc:

                        answer = (
                            "I couldn't generate an answer right now. "
                            f"Backend message: {exc}"
                        )

                    # Save assistant answer.
                    st.session_state.chat.append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )

                    # Rerun redraws both messages above the input.
                    st.rerun()


# ---------------------------------------------------------------------
# My analysis page
# ---------------------------------------------------------------------
elif page == "My analysis":

    st.markdown(
        """
        <section class="vm-hero">
          <div class="vm-eyebrow">YOUR WORKSPACE</div>
          <div class="vm-title">
            Your recent <span class="vm-gradient">analysis.</span>
          </div>
          <div class="vm-subtitle">
            Your current session analysis is available here.
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.result:

        st.markdown(
            f"**{safe(st.session_state.result.get('title'), 'Video analysis')}**"
        )

        st.caption(
            f"Video ID: {safe(st.session_state.result.get('video_id'))}"
        )

        st.info(
            "Open Studio to continue exploring this analysis."
        )

    else:

        st.info(
            "No analysis in this session yet. Open Studio to analyse a video."
        )


# ---------------------------------------------------------------------
# About page
# ---------------------------------------------------------------------
else:

    st.markdown(
        """
        <section class="vm-hero">
          <div class="vm-eyebrow">ABOUT THE PRODUCT</div>
          <div class="vm-title">
            A smarter way to <span class="vm-gradient">learn from video.</span>
          </div>
          <div class="vm-subtitle">
            VideoMind AI combines speech transcription, language models and
            retrieval-augmented generation to turn video content into knowledge
            you can explore.
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    about_cols = st.columns(2, gap="medium")

    with about_cols[0]:
        feature(
            "◉",
            "Speech to text",
            "Whisper and Sarvam-powered transcription routes.",
        )

    with about_cols[1]:
        feature(
            "⌕",
            "Grounded Q&A",
            "Ask questions against the transcript using your existing RAG pipeline.",
        )


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------
render_footer()