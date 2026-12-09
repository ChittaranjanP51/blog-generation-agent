"""Application settings, read from environment variables and a local .env file."""

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

DEFAULT_MODEL = "openai:gpt-6.2-sol"


@dataclass(frozen=True)
class Settings:
    # "provider:model", e.g. "openai:gpt-6.2-sol" or "groq:llama-3.3-70b-versatile".
    llm_model: str
    # None keeps the model's own default. OpenAI's reasoning models may reject other values.
    llm_temperature: float | None
    # Web research is optional: without a key the agent writes from the model's own knowledge.
    tavily_api_key: str | None
    search_max_results: int


@lru_cache
def get_settings() -> Settings:
    # Loads .env into os.environ, so the provider SDK (OPENAI_API_KEY)
    # and LangSmith tracing (LANGSMITH_*) pick up their settings too.
    load_dotenv()
    temperature = os.getenv("LLM_TEMPERATURE")
    return Settings(
        llm_model=os.getenv("LLM_MODEL") or DEFAULT_MODEL,
        llm_temperature=float(temperature) if temperature else None,
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        search_max_results=int(os.getenv("SEARCH_MAX_RESULTS", "5")),
    )
