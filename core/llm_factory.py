
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from groq import (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)

load_dotenv()


def get_llm(
    temperature: float = 0.3,
    max_tokens: int = 4096,
    reasoning_effort: str = "low"
):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Please check your .env file."
        )

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        reasoning_format="hidden",
        request_timeout=120,
        max_retries=0
    )

    # Retry only temporary failures.
    reliable_llm = llm.with_retry(
        retry_if_exception_type=(
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
        ),
        stop_after_attempt=3,
        wait_exponential_jitter=True,
        exponential_jitter_params={
            "initial": 2,
            "max": 20,
            "exp_base": 2,
            "jitter": 1
        }
    )

    return reliable_llm
