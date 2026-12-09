"""Fakes for the LLM and search tool, so tests run offline and without API keys."""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

TITLE = "Vector Databases Explained"
BODY = "## Why it matters\n\nVector databases store embeddings."


def _fake_chat(messages):
    """Answer like each agent would, keyed on the agent named in the system prompt."""
    system, user = messages[0].content, messages[-1].content
    if "Translation Agent" in system:
        return AIMessage(user.upper())  # an "translation" that is easy to assert on
    if "Title Agent" in system:
        return AIMessage(f'"{TITLE}"')  # quoted, to check the title gets cleaned
    if "Content Agent" in system:
        assert TITLE in user, "Content Agent should receive the Title Agent's title"
        return AIMessage(BODY)
    raise AssertionError(f"Unexpected prompt: {system}")


def _fake_search(args):
    return {
        "results": [
            {
                "title": "What is a vector database?",
                "url": "https://example.com/vector-db",
                "content": "Vector databases index embeddings for similarity search.",
            }
        ]
    }


@pytest.fixture
def fake_llm():
    return RunnableLambda(_fake_chat)


@pytest.fixture
def fake_search():
    return RunnableLambda(_fake_search)
