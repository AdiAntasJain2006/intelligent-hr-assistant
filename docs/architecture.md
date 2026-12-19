# System architecture

This guide explains the main parts of the AAJ Corporation HR Assistant and how they work together.

## At a glance

```mermaid
flowchart LR
    User["User"] --> UI["Streamlit app or CLI"]
    UI --> Safety["Input and output checks"]
    UI --> Agent["HR agent"]
    Agent --> Search["Policy search tool"]
    Search --> Qdrant["Qdrant vector database"]
    Agent --> Gateway["LiteLLM gateway"]
    Safety --> Gateway
    Gateway --> Providers["Groq, with configured fallbacks"]
    Gateway -. "Cache when eligible" .-> Cache["Local memory or Redis"]
    UI -. "When enabled" .-> LangSmith["LangSmith tracing"]
```

## Main parts

### User interfaces

- **`app.py`** runs the Streamlit web app. A user supplies Groq, Jina AI, and Qdrant credentials in the setup form. The app keeps the active clients in that Streamlit session and does not write those credentials to project files.
- **`main.py`** runs the command-line chat app. It uses credentials from the environment or `.env` file.
- **`evaluation.py`** starts the quality evaluation in `hr_assistant/run_eval.py`. The evaluation uses an LLM judge and LangSmith datasets when configured.

### Policy search

- **`data/HR_Data.txt`** is the HR handbook used as the assistant's knowledge source.
- **`hr_assistant/document_loader.py`** loads the handbook; **`splitter.py`** splits it into overlapping chunks (500 characters with 50 characters of overlap).
- **`embeddings.py`** uses Jina AI's `jina-embeddings-v4` model to create vectors.
- **`vector_store.py`**, together with the web setup in `app.py`, stores and retrieves vectors with Qdrant.
- **`tools.py`** exposes the search as the `search_hr_policy` tool. The retriever requests up to five matching chunks.

### LiteLLM gateway

`hr_assistant/gateways.py` provides a common interface for chat, safety checks, and evaluation judging. The web app creates a gateway for each Streamlit session; the CLI and evaluation use a process-wide gateway configured from environment variables.

Groq is the primary provider. If the matching API keys are configured, Gemini is added as a fallback. OpenRouter is available for chat and judge calls, but not for guardrail calls. A second Groq model is also added when it differs from the primary. The gateway configures LiteLLM Router retries, request timeouts, and model cooldowns in `hr_assistant/config.py`.

LiteLLM caching is configured for one hour by default, using local memory or Redis when `REDIS_URL` is set. A request is eligible for caching only when its temperature is at most 0.5, caching has not been disabled, and no tools are attached. Agent chat requests include a search tool, so they bypass this cache; safety and judge calls can use it.

### Safety and monitoring

- **`hr_assistant/guardrails.py`** defines the input and output safety policies used by the CLI pipeline. The web app applies the same policies in `app.py`. If a safety check errors or cannot be parsed, the request is blocked.
- **`hr_assistant/logger.py`** writes application logs to the `logs/` directory and the console.
- **LangSmith tracing** is optional. The web app enables tracing for a turn when `LANGSMITH_TRACING=true` and a server-side `LANGSMITH_API_KEY` are configured. CLI and evaluation tracing use the LangSmith environment configuration as well.

### Running and deployment

- **Local:** Run `streamlit run app.py` for the web app, `python main.py` for the CLI, or `python evaluation.py` for evaluation.
- **Docker Compose:** `docker-compose.yml` starts the web app and a local Qdrant service. CLI and evaluation containers are available through their Compose profiles.
- **Render:** The web app can run as a single Streamlit service. Optional server-side fallback keys, Redis, and LangSmith settings come from environment variables.

## Project map

| Path | What it does |
|---|---|
| `app.py` | Streamlit interface and per-session setup |
| `main.py` | Command-line chat entry point |
| `evaluation.py` | Evaluation entry point |
| `data/HR_Data.txt` | HR handbook used for answers |
| `hr_assistant/config.py` | Models, timeouts, chunk sizes, and environment settings |
| `hr_assistant/gateways.py` | LiteLLM routing, fallbacks, caching, and gateway stats |
| `hr_assistant/guardrails.py` | Input and output safety policies and checks |
| `hr_assistant/pipeline.py` | Setup and request flow for CLI and evaluation |
| `hr_assistant/vector_store.py` | Qdrant storage and retrieval helpers |
| `hr_assistant/tools.py` | HR policy search tool |
| `hr_assistant/agent.py` | LangChain agent setup |
| `hr_assistant/tracing.py` | LangSmith tracing status logging |
| `hr_assistant/logger.py` | File and console logging |
| `hr_assistant/run_eval.py` | Evaluation dataset and judge logic |
| `Dockerfile`, `docker-compose.yml` | Container setup |
| `docs/flow.md` | Step-by-step request walkthrough |
