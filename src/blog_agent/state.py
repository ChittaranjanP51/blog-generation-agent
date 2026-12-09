"""The global state that flows through the graph."""

from typing import NotRequired, TypedDict


class Source(TypedDict):
    title: str
    url: str


class BlogState(TypedDict):
    """Shared state for every node in the graph.

    Each node reads what earlier nodes wrote and returns only the keys it changes.
    LangGraph merges those updates, which is how the Title Agent's title reaches
    the Content Agent without being passed along by hand.
    """

    # Inputs from the API request.
    topic: str
    language: str

    # Filled in as the graph runs.
    research: NotRequired[str]  # research node: notes from web search
    sources: NotRequired[list[Source]]  # research node: where the notes came from
    title: NotRequired[str]  # Title Agent (rewritten by the Translation Agent)
    content: NotRequired[str]  # Content Agent: Markdown body (rewritten by the Translation Agent)
    markdown: NotRequired[str]  # formatter: full post as Markdown
    html: NotRequired[str]  # formatter: full post as HTML
