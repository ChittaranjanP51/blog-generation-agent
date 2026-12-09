"""Wires the nodes into a LangGraph workflow.

    START -> research -> title_agent -> content_agent --(english)--> formatter -> END
                                                    \\--(other)--> translator -> formatter
"""

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from blog_agent.nodes import BlogNodes, route_by_language
from blog_agent.state import BlogState


def build_graph(llm: Runnable, search: Runnable | None = None) -> CompiledStateGraph:
    nodes = BlogNodes(llm, search)

    builder = StateGraph(BlogState)
    builder.add_node("research", nodes.research)
    builder.add_node("title_agent", nodes.title_agent)
    builder.add_node("content_agent", nodes.content_agent)
    builder.add_node("translator", nodes.translator)
    builder.add_node("formatter", nodes.formatter)

    builder.add_edge(START, "research")
    builder.add_edge("research", "title_agent")
    builder.add_edge("title_agent", "content_agent")
    # Router: after writing, decide whether the post needs translating.
    builder.add_conditional_edges("content_agent", route_by_language, ["translator", "formatter"])
    builder.add_edge("translator", "formatter")
    builder.add_edge("formatter", END)

    return builder.compile()
