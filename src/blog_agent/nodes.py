"""Graph nodes. Each node is one step of the agent: it reads the state and returns an update."""

import logging
from typing import Any, Literal

import markdown
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_core.tools import ToolException

from blog_agent.state import BlogState, Source

logger = logging.getLogger(__name__)

TITLE_PROMPT = (
    "You are the Title Agent on a blog team. Write one catchy, SEO-friendly title for a blog "
    "post on the user's topic. Reply with the title only: a single line, no quotes, no Markdown."
)

CONTENT_PROMPT = (
    "You are the Content Agent on a blog team. Write a complete blog post in Markdown for the "
    "given title and topic. Start with an engaging introduction, organise the body under "
    "## section headings, use short paragraphs, and add bullet points or code blocks where they "
    "help. End with a conclusion. When research notes are provided, base facts on them and do "
    "not invent statistics or quotes. Do not repeat the title as a heading; it is added separately."
)

TRANSLATION_PROMPT = (
    "You are the Translation Agent on a blog team. Translate the user's text into {language}. "
    "Keep the Markdown formatting, code blocks and URLs unchanged, and make the result read "
    "naturally for native speakers. Reply with the translation only."
)

NO_RESEARCH = "(No web research available. Write from your own knowledge.)"


def route_by_language(state: BlogState) -> Literal["translator", "formatter"]:
    """Conditional edge: send non-English posts through the Translation Agent."""
    return "formatter" if state["language"].lower() == "english" else "translator"


class BlogNodes:
    """The nodes of the blog graph, sharing one LLM and an optional search tool."""

    def __init__(self, llm: Runnable, search: Runnable | None = None) -> None:
        # StrOutputParser turns the model's message into plain text for any provider.
        self.llm = llm | StrOutputParser()
        self.search = search

    async def research(self, state: BlogState) -> dict[str, Any]:
        """Gather up-to-date facts about the topic from the web."""
        if self.search is None:
            logger.info("No search tool configured; skipping web research.")
            return {"research": NO_RESEARCH, "sources": []}

        try:
            response = await self.search.ainvoke({"query": state["topic"]})
        except ToolException:
            # Tavily raises ToolException when a search returns no results.
            logger.info("Web search found nothing for %r.", state["topic"])
            return {"research": NO_RESEARCH, "sources": []}
        # Tavily reports other failures (bad key, rate limit) in the response instead of raising.
        if "error" in response:
            raise RuntimeError(f"Web search failed: {response['error']}")

        results = response["results"]
        notes = "\n\n".join(
            f"[{i}] {r['title']} ({r['url']})\n{r['content']}" for i, r in enumerate(results, 1)
        )
        sources = [Source(title=r["title"], url=r["url"]) for r in results]
        return {"research": notes, "sources": sources}

    async def title_agent(self, state: BlogState) -> dict[str, Any]:
        """Write the blog title."""
        title = await self.llm.ainvoke(
            [
                SystemMessage(TITLE_PROMPT),
                HumanMessage(f"Topic: {state['topic']}\n\nResearch notes:\n{state['research']}"),
            ]
        )
        return {"title": _clean_title(title)}

    async def content_agent(self, state: BlogState) -> dict[str, Any]:
        """Write the blog body for the title chosen by the Title Agent."""
        content = await self.llm.ainvoke(
            [
                SystemMessage(CONTENT_PROMPT),
                HumanMessage(
                    f"Title: {state['title']}\nTopic: {state['topic']}\n\n"
                    f"Research notes:\n{state['research']}"
                ),
            ]
        )
        return {"content": content.strip()}

    async def translator(self, state: BlogState) -> dict[str, Any]:
        """Translate the title and body into the requested language."""
        system = SystemMessage(TRANSLATION_PROMPT.format(language=state["language"]))
        title, content = await self.llm.abatch(
            [
                [system, HumanMessage(state["title"])],
                [system, HumanMessage(state["content"])],
            ]
        )
        return {"title": _clean_title(title), "content": content.strip()}

    def formatter(self, state: BlogState) -> dict[str, Any]:
        """Assemble the final post as Markdown and HTML."""
        doc = f"# {state['title']}\n\n{state['content']}\n"
        html = markdown.markdown(doc, extensions=["fenced_code", "tables"])
        return {"markdown": doc, "html": html}


def _clean_title(text: str) -> str:
    """Keep the first line and drop quotes or Markdown the model may have wrapped it in."""
    first_line = text.strip().partition("\n")[0]
    return first_line.strip().strip("\"'*#").strip()
