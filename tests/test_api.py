import pytest
from conftest import TITLE
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from blog_agent.api import app, get_graph
from blog_agent.graph import build_graph


@pytest.fixture
def client(fake_llm, fake_search):
    # TestClient is used without `with`, so the startup hook (which needs real API keys)
    # does not run. Requests get a graph built on the fake LLM and search tool instead.
    app.dependency_overrides[get_graph] = lambda: build_graph(fake_llm, fake_search)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_create_blog(client):
    response = client.post("/blogs", json={"topic": "  vector databases  "})

    assert response.status_code == 200
    data = response.json()
    assert data["topic"] == "vector databases"
    assert data["language"] == "english"
    assert data["title"] == TITLE
    assert data["markdown"].startswith(f"# {TITLE}")
    assert data["html"].startswith(f"<h1>{TITLE}</h1>")
    assert data["sources"][0]["url"] == "https://example.com/vector-db"


def test_rejects_too_short_topic(client):
    response = client.post("/blogs", json={"topic": "ai"})
    assert response.status_code == 422


def test_llm_failure_returns_502(client):
    def broken_llm(_messages):
        raise RuntimeError("invalid API key")

    app.dependency_overrides[get_graph] = lambda: build_graph(RunnableLambda(broken_llm))

    response = client.post("/blogs", json={"topic": "vector databases"})

    assert response.status_code == 502
    assert "invalid API key" in response.json()["detail"]
