import asyncio

from conftest import BODY, TITLE

from blog_agent.graph import build_graph


def run(graph, language="english"):
    return asyncio.run(graph.ainvoke({"topic": "vector databases", "language": language}))


def test_english_post_skips_translation(fake_llm, fake_search):
    result = run(build_graph(fake_llm, fake_search))

    assert result["title"] == TITLE
    assert result["markdown"] == f"# {TITLE}\n\n{BODY}\n"
    assert f"<h1>{TITLE}</h1>" in result["html"]
    assert "<h2>Why it matters</h2>" in result["html"]
    assert result["sources"] == [
        {"title": "What is a vector database?", "url": "https://example.com/vector-db"}
    ]


def test_other_language_routes_through_translator(fake_llm, fake_search):
    result = run(build_graph(fake_llm, fake_search), language="French")

    # The fake translator upper-cases text, so this proves the translator node ran.
    assert result["title"] == TITLE.upper()
    assert "<h2>WHY IT MATTERS</h2>" in result["html"]


def test_runs_without_search_tool(fake_llm):
    result = run(build_graph(fake_llm, search=None))

    assert result["sources"] == []
    assert result["title"] == TITLE
