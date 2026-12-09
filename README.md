# Blog Generation Agent

An autonomous blog writer built with **LangGraph** and served by a **FastAPI** backend.
Give it a topic and it researches the web, writes a title and a full post, translates it
when asked, and returns the result as Markdown and HTML. Every run can be traced in **LangSmith**.

## How it works

```mermaid
graph TD
    START([topic + language]) --> research["research<br/>(Tavily web search)"]
    research --> title_agent[Title Agent]
    title_agent --> content_agent[Content Agent]
    content_agent -. english .-> formatter
    content_agent -. other language .-> translator[Translation Agent]
    translator --> formatter["formatter<br/>(Markdown + HTML)"]
    formatter --> END([blog post])
```

- **Global state** ([state.py](src/blog_agent/state.py)): one `BlogState` dict flows through
  the graph. Each node returns only the keys it changes, so the Title Agent's title reaches
  the Content Agent automatically.
- **Conditional edge / router** ([nodes.py](src/blog_agent/nodes.py), `route_by_language`):
  English posts go straight to the formatter; any other language goes through the Translation Agent.
- **LLM**: OpenAI GPT-6.2 Sol by default. Any provider works by changing `LLM_MODEL` (see below).
- **Web research** is optional. Without a Tavily key the agent writes from the model's own knowledge.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```powershell
cd blog-generation-agent
uv sync                      # creates .venv and installs everything from uv.lock
copy .env.example .env       # then fill in your keys
```

| Variable | Required | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | yes (for the default model) | https://platform.openai.com/api-keys |
| `TAVILY_API_KEY` | no, enables web research | https://app.tavily.com |
| `LANGSMITH_API_KEY` + `LANGSMITH_TRACING=true` | no, enables tracing | https://smith.langchain.com |

**Choosing a model:** `LLM_MODEL=openai:gpt-6.2-sol` balances quality and cost. Use
`openai:gpt-6.2-astra` for the strongest writing or `openai:gpt-6-luna` for the lowest cost.
`LLM_TEMPERATURE` is unset by default because OpenAI's reasoning models may reject custom values.

**Using Llama on Groq instead:** run `uv add langchain-groq`, then set
`LLM_MODEL=groq:llama-3.3-70b-versatile` and `GROQ_API_KEY` in `.env`.

## Run

```powershell
uv run blog-agent                                      # http://127.0.0.1:8000
uv run uvicorn blog_agent.api:app --reload             # same, with auto-reload while coding
```

Interactive API docs: http://127.0.0.1:8000/docs

### API

`POST /blogs`

```json
{ "topic": "How vector databases power RAG applications", "language": "french" }
```

`language` is optional and defaults to `english`. The response contains `title`, `markdown`,
`html` and the `sources` used for research. If the LLM or search provider fails, the API returns `502`
with the provider's error message.

`GET /health` returns `{"status": "ok"}`.

### Postman

Import [postman_collection.json](postman_collection.json). It has a health check and
English and French blog requests, using a `baseUrl` variable that defaults to `http://127.0.0.1:8000`.

## Observability with LangSmith

With `LANGSMITH_TRACING=true` and a key set, every request appears in your LangSmith project as a
`blog-generation` run. It shows each node, the prompts, token usage and latency. Runs are tagged
`lang:<language>` and carry the topic as metadata, so you can filter them in the dashboard.

## Tests

```powershell
uv run pytest
```

The tests use a fake LLM and a fake search tool, so they need no API keys or network access.
They cover both branches of the router and the API's success, validation and error responses.

## Project layout

```
src/blog_agent/
  config.py      settings from environment / .env
  providers.py   LLM and Tavily search factories
  state.py       BlogState, the global graph state
  nodes.py       research, Title, Content and Translation Agents, formatter, router
  graph.py       wires the nodes into the LangGraph workflow
  schemas.py     API request/response models
  api.py         FastAPI app and `blog-agent` entry point
tests/           graph and API tests with fakes
```
