
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.llm_factory import get_llm


# --------------------------------------------------
# COMMON LCEL CHAIN BUILDER
# --------------------------------------------------

def build_chain(
    system_prompt: str,
    max_tokens: int = 2048
):

    llm = get_llm(
        temperature=0.1,
        max_tokens=max_tokens
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Source transcript:\n\n{text}")
    ])

    return prompt | llm | StrOutputParser()


# --------------------------------------------------
# TRANSCRIPT VALIDATION
# --------------------------------------------------

def validate_transcript(transcript: str):

    if not transcript or not transcript.strip():

        raise ValueError(
            "Transcript cannot be empty."
        )


# --------------------------------------------------
# ACTION ITEM EXTRACTION
# --------------------------------------------------

def extract_action_items(transcript: str) -> str:

    validate_transcript(transcript)

    chain = build_chain(
        """
You are an accurate information extraction assistant.

Extract ONLY explicit action items from the transcript.

An action item is a specific task or commitment
that someone is expected to perform.

For every action item identify:

1. Task description
2. Owner, if explicitly identified
3. Deadline, if explicitly mentioned
4. Relevant context

STRICT RULES:

- Extract only tasks supported by the transcript.
- Never invent tasks, owners or deadlines.
- Do not convert general advice into assigned tasks.
- Do not treat personal experiences as assignments.
- Do not include advertisements or promotional offers.
- Do not include like, share or subscribe requests.
- Do not assume that a speaker's intention is an assigned task.

If the owner is not explicitly identified, write:
Not specified.

Never infer an owner from the surrounding context.

If no actual action items exist, return exactly:

No explicit action items found.

Use a numbered list.
        """
    )

    return chain.invoke({
        "text": transcript
    }).strip()


# --------------------------------------------------
# KEY DECISION EXTRACTION
# --------------------------------------------------


def extract_key_decisions(transcript: str) -> str:

    validate_transcript(transcript)

    chain = build_chain(
        """
You are an accurate decision extraction assistant.

Identify ONLY explicit decisions made or confirmed
in the source transcript.

A decision means a clear choice, agreement,
approval, rejection or commitment.

IMPORTANT DISTINCTION:

A task assignment is not automatically a decision.

Examples:

1. "My manager asked me to complete the documents."
   This is an action item, NOT a key decision.

2. "We decided to schedule another meeting."
   This IS a key decision.

3. "I need to submit the documents by Monday."
   This is an action or commitment, NOT necessarily
   a key decision.

4. "We agreed to select Python for the project."
   This IS a key decision.

For every confirmed decision include:

1. Decision
2. Relevant reason or context
3. Responsible person or organization,
   if explicitly identified

STRICT RULES:

- Do not extract ordinary task assignments as decisions.
- Do not duplicate action items unnecessarily.
- Do not interpret general opinions as decisions.
- Do not convert predictions into decisions.
- Do not invent names, reasons or responsibilities.
- Preserve the original meaning.

If no explicit decisions exist, return exactly:

No explicit decisions found.

Use a numbered list.
        """
    )

    return chain.invoke({
        "text": transcript
    }).strip()


# --------------------------------------------------
# UNRESOLVED QUESTION EXTRACTION
# --------------------------------------------------

def extract_questions(transcript: str) -> str:

    validate_transcript(transcript)

    chain = build_chain(
        """
You are an accurate transcript analysis assistant.

Identify questions that remain unanswered in the
source transcript and issues explicitly left unresolved.

For each item include:

1. Unresolved question or issue
2. Relevant context
3. Follow-up information, if explicitly mentioned

STRICT RULES:

- Do not include questions already answered.
- Do not invent questions.
- Do not treat rhetorical questions as unresolved issues.
- Do not create follow-up tasks unless explicitly stated.
- Do not assume missing information is a pending issue.

If no unresolved questions exist, return exactly:

No unresolved questions found.

Use a numbered list.
        """
    )

    return chain.invoke({
        "text": transcript
    }).strip()


# --------------------------------------------------
# RECOMMENDATION EXTRACTION
# --------------------------------------------------

def extract_recommendations(transcript: str) -> str:

    validate_transcript(transcript)

    chain = build_chain(
        """
You are an evidence-based transcript analysis assistant.

Your task is to extract recommendations and calls to
action from the source transcript.

You MUST return exactly these three categories:

1. Explicit Recommendations / Advice
2. Promotional Recommendations
3. Audience Calls to Action

CATEGORY 1:
EXPLICIT RECOMMENDATIONS / ADVICE

Include only advice or suggestions that the speaker
actually gives to viewers or other people.

Examples:
- The speaker advises viewers to prepare before interviews.
- The speaker recommends practising Python regularly.

IMPORTANT:
A speaker describing their personal experience
is NOT automatically giving advice.

A speaker saying "I took a deep breath"
does not mean they recommend everyone take a deep breath.

Do not generate generic advice.

CATEGORY 2:
PROMOTIONAL RECOMMENDATIONS

Include explicit promotion of:

- Courses
- Products
- Services
- Companies
- Paid programmes
- Websites
- Promotional offers

Do not treat a simple company mention as an advertisement.

CATEGORY 3:
AUDIENCE CALLS TO ACTION

Include explicit requests such as:

- Like the video
- Share the video
- Subscribe to the channel
- Comment below
- Register using a link
- Visit a website

STRICT RULES:

1. Use ONLY information from the transcript.
2. Never invent recommendations.
3. Never convert personal experiences into advice.
4. Never convert an event into a recommendation.
5. Do not confuse promotional content with genuine advice.
6. Avoid duplicate recommendations.
7. Keep the original meaning.
8. If a category has no supported results, write:
   None found.

OUTPUT FORMAT:

1. Explicit Recommendations / Advice
   - ...

2. Promotional Recommendations
   - ...

3. Audience Calls to Action
   - ...

Always return all three headings.
        """,
        max_tokens=4096
    )

    result = chain.invoke({
        "text": transcript
    })

    if not result or not result.strip():

        raise RuntimeError(
            "Recommendation extraction returned empty output."
        )

    return result.strip()
