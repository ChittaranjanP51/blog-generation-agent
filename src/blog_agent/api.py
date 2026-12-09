"""FastAPI backend that exposes the blog agent over HTTP."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from langgraph.graph.state import CompiledStateGraph

from blog_agent.config import get_settings
from blog_agent.graph import build_graph
from blog_agent.providers import build_llm, build_search_tool
from blog_agent.schemas import BlogRequest, BlogResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Build the graph once at startup, so a missing API key fails fast instead of on the first request.
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    search = build_search_tool(settings)
    app.state.graph = build_graph(build_llm(settings), search)
    logger.info(
        "Blog agent ready: model=%s, web search=%s",
        settings.llm_model,
        "on" if search else "off (set TAVILY_API_KEY to enable)",
    )
    yield


app = FastAPI(
    title="Blog Generation Agent",
    description="Autonomous blog writer built with LangGraph: research, title, content, translation.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_graph(request: Request) -> CompiledStateGraph:
    return request.app.state.graph


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/blogs", response_model=BlogResponse)
async def create_blog(
    body: BlogRequest,
    graph: Annotated[CompiledStateGraph, Depends(get_graph)],
) -> BlogResponse:
    """Research, write and (optionally) translate a blog post on the given topic."""
    try:
        result = await graph.ainvoke(
            {"topic": body.topic, "language": body.language},
            # Shows up in LangSmith, so runs can be found and filtered by topic or language.
            config={
                "run_name": "blog-generation",
                "tags": ["blog-agent", f"lang:{body.language.lower()}"],
                "metadata": {"topic": body.topic, "language": body.language},
            },
        )
    except Exception as exc:
        # Upstream failures (LLM or search provider) are reported as a bad gateway.
        logger.exception("Blog generation failed")
        raise HTTPException(status_code=502, detail=f"Blog generation failed: {exc}") from exc

    return BlogResponse(
        topic=body.topic,
        language=body.language,
        title=result["title"],
        markdown=result["markdown"],
        html=result["html"],
        sources=result["sources"],
    )


def main() -> None:
    """Entry point for `uv run blog-agent`."""
    uvicorn.run("blog_agent.api:app", host="127.0.0.1", port=8000)
