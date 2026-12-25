
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.llm_factory import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


SUMMARY_PROFILES = {

    "meeting": """
Generate a structured meeting summary using these sections:

1. Meeting Overview
2. Objectives
3. Main Discussion Topics
4. Key Decisions
5. Action Items
6. Open Questions, Risks and Blockers
7. Next Steps

Include only information explicitly present in the transcript.
""",

    "vlog": """
Generate a natural summary of this personal video.

Use these sections:

1. Video Overview
2. Personal Experience / Main Story
3. Key Events
4. People and Places Mentioned
5. Important Facts
6. Personal Reflections and Takeaways
7. Audience Calls to Action (only if present)

Do not force meeting-related sections into a vlog.
""",

    "educational": """
Summarize this educational video using:

1. Lesson Overview
2. Learning Objectives
3. Main Concepts Explained
4. Important Steps or Processes
5. Tools and Technologies
6. Examples
7. Key Takeaways
8. Practice Suggestions (only when supported)

Explain technical concepts clearly.
""",

    "news": """
Summarize this news or commentary video using:

1. News Overview
2. Main Developments
3. People and Organizations Mentioned
4. Important Facts and Figures
5. Reported or Unconfirmed Information
6. Context and Possible Implications
7. Key Takeaways

Clearly distinguish reported claims from confirmed facts.
""",

    "podcast": """
Summarize this podcast or interview using:

1. Conversation Overview
2. Host and Guests (if identifiable)
3. Main Discussion Themes
4. Important Viewpoints
5. Examples and Experiences
6. Advice or Insights
7. Unanswered Questions
8. Key Takeaways
""",

    "entertainment": """
Summarize this entertainment content using:

1. Content Overview
2. Main Story or Performance
3. People or Characters
4. Important Events and Highlights
5. Memorable Moments
6. Key Takeaways
""",

    "general": """
Summarize this content using:

1. Content Overview
2. Main Topics
3. Important Information
4. Key Takeaways
"""
}


def summarize(transcript: str, content_type: str = "general") -> str:

    if not transcript or not transcript.strip():
        return "No transcript available for summarization."

    content_type = content_type.lower().strip()

    if content_type not in SUMMARY_PROFILES:
        content_type = "general"

    llm = get_llm(
        temperature=0.2,
        max_tokens=4096
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(transcript)

    summary_instruction = SUMMARY_PROFILES[content_type]

    # First stage: summarize individual chunks.
    partial_summaries = []

    print(
        f"[Summarizer] Processing {len(chunks)} chunks "
        f"for content type: {content_type}"
    )

    for index, chunk in enumerate(chunks):

        print(
            f"[Summarizer] Processing chunk "
            f"{index + 1}/{len(chunks)}"
        )

        prompt = f"""
You are an expert content summarizer.

CONTENT TYPE: {content_type}

Summarize the following transcript section.

Instructions:
- Preserve important facts and names.
- Do not invent information.
- Do not add unsupported conclusions.
- Avoid repeating the same information.
- Retain important figures and dates.

TRANSCRIPT SECTION:

{chunk}

Return a concise but informative summary.
"""

        response = llm.invoke(prompt)
        partial_summaries.append(response.content)

    # Second stage: combine all partial summaries.
    combined_summary = "\n\n".join(partial_summaries)

    final_prompt = f"""
You are an expert video summarization assistant.

The content has been classified as:

{content_type.upper()}

Create the final structured summary.

FOLLOW THIS FORMAT:

{summary_instruction}

SOURCE SUMMARIES:

{combined_summary}

IMPORTANT RULES:

- Use only information supported by the source summaries.
- Do not invent names, dates, facts or decisions.
- Avoid unnecessary repetition.
- If a section has no relevant information, omit it.
- Keep the summary clear, organized and useful.
"""

    final_response = llm.invoke(final_prompt)

    return final_response.content



# --------------------------------------------------
# TITLE GENERATION
# --------------------------------------------------

def generate_title(transcript: str) -> str:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    llm = get_llm(temperature=0.1)

    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an expert content title generator.

Generate a short, meaningful title based ONLY on the
provided transcript.

RULES:

1. Maximum 8 words.
2. Do not invent names or technical terms.
3. Focus on the main subject.
4. Avoid clickbait.
5. Do not add dates unless explicitly mentioned.
6. Return ONLY the title.
            """
        ),
        ("human", "Transcript:\n\n{text}")
    ])

    title_chain = title_prompt | llm | StrOutputParser()

    title = title_chain.invoke({
        "text": transcript[:4000]
    })

    return title.strip().strip('"').strip("'")
