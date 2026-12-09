"""Factories for the external services the agent talks to: the LLM and web search."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_tavily import TavilySearch

from blog_agent.config import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    """Create the chat model named by LLM_MODEL.

    OpenAI is the default. Any provider supported by init_chat_model works once its
    package is installed, e.g. `uv add langchain-groq` for "groq:llama-3.3-70b-versatile".
    """
    # Only send a temperature when one is configured; reasoning models may reject it.
    kwargs = {} if settings.llm_temperature is None else {"temperature": settings.llm_temperature}
    return init_chat_model(settings.llm_model, **kwargs)


def build_search_tool(settings: Settings) -> TavilySearch | None:
    """Create the Tavily web search tool, or None when no API key is configured."""
    if not settings.tavily_api_key:
        return None
    return TavilySearch(max_results=settings.search_max_results)
