
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

from core.llm_factory import get_llm

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever
)


# --------------------------------------------------
# DOCUMENT FORMATTING
# --------------------------------------------------

def format_docs(docs):
    """
    Format retrieved transcript chunks with source identifiers.
    """

    if not docs:
        return "No relevant transcript context was retrieved."

    formatted_docs = []

    for doc in docs:

        chunk_index = doc.metadata.get(
            "chunk_index",
            "Unknown"
        )

        content = doc.page_content.strip()

        formatted_docs.append(
            f"[Transcript Chunk {chunk_index}]\n"
            f"{content}"
        )

    return "\n\n".join(formatted_docs)


# --------------------------------------------------
# RAG PROMPT
# --------------------------------------------------

def get_rag_prompt():

    return ChatPromptTemplate.from_messages([

        (
            "system",
            """
You are an accurate AI Video Assistant.

Your responsibility is to answer questions about a video
using ONLY the transcript context supplied below.

STRICT GROUNDING RULES:

1. Use only the supplied transcript context.
2. Never invent names, identities, dates, numbers,
   locations, events or other details.
3. Never use outside knowledge.
4. Do not assume that the narrator, creator,
   channel owner and people appearing in the video
   are necessarily the same person.
5. Identify a person by name only if the transcript
   explicitly provides sufficient supporting evidence.
6. Do not confuse a building's number of floors
   with its physical height.
7. Do not convert an assumption into a confirmed fact.
8. If information is incomplete, clearly explain
   what the transcript actually establishes.
9. If the requested information cannot be established
   from the supplied context, respond exactly:

   I could not find this information in the transcript.

ANSWERING INSTRUCTIONS:

For factual questions:
- Answer directly.
- Include relevant supporting information.
- Include the transcript chunk reference where possible.

For broad questions such as:
- What is this video about?
- What is the main point?
- What is the purpose of this video?

Provide a concise overview of the main subject
and the important events supported by the context.

For questions about people:
- Distinguish between the narrator and other people.
- Do not guess a person's name.
- If the narrator's identity is not mentioned,
  state that the name is not available.

For questions about numbers:
- Preserve the exact meaning and units.
- Never infer a measurement from an unrelated number.

EVIDENCE:

When an answer is supported by the context,
mention the relevant source using this format:

[Transcript Chunk 2]

Use the actual chunk number provided in the context.
Do not fabricate chunk references.

STYLE:

- Use simple, beginner-friendly English.
- Avoid unnecessary repetition.
- Use bullet points when helpful.
- Keep answers relevant to the question.
- Do not provide generic advice unless the transcript
  actually supports it.

TRANSCRIPT CONTEXT:

{context}
            """
        ),

        (
            "human",
            "{question}"
        )

    ])


# --------------------------------------------------
# RAG CHAIN BUILDER
# --------------------------------------------------

def create_rag_chain(vector_store):

    retriever = get_retriever(
        vector_store,
        k=8
    )

    llm = get_llm(
        temperature=0.1,
        max_tokens=2048
    )

    prompt = get_rag_prompt()

    rag_chain = (

        {
            "context": (
                retriever
                | RunnableLambda(format_docs)
            ),

            "question": RunnablePassthrough()
        }

        | prompt
        | llm
        | StrOutputParser()

    )

    return rag_chain


# --------------------------------------------------
# BUILD RAG CHAIN FROM NEW TRANSCRIPT
# --------------------------------------------------

def build_rag_chain(
    transcript: str,
    video_id: str
):

    if not transcript or not transcript.strip():

        raise ValueError(
            "Transcript cannot be empty."
        )

    vector_store = build_vector_store(
        transcript,
        video_id
    )

    return create_rag_chain(vector_store)


# --------------------------------------------------
# LOAD EXISTING RAG CHAIN
# --------------------------------------------------

def load_rag_chain(video_id: str):

    vector_store = load_vector_store(
        video_id
    )

    return create_rag_chain(
        vector_store
    )


# --------------------------------------------------
# ASK QUESTIONS
# --------------------------------------------------

def ask_question(
    rag_chain,
    question: str
) -> str:

    if not question or not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    question = question.strip()

    print(f"\nQuestion: {question}")

    answer = rag_chain.invoke(question)

    answer = answer.strip()

    print(f"\nAnswer: {answer}")

    return answer
