# AAJ Corporation — HR Policy Assistant

An AI-powered **HR Assistant** for **AAJ Corporation** built with **Streamlit**, **LangChain**, **LiteLLM**, **Groq**, **Jina AI**, **Qdrant**, and **LangSmith**.

Anyone can open the web app and use **their own** Groq, Jina AI, and Qdrant credentials to ask HR questions. The assistant answers from AAJ Corporation's HR handbook (`data/HR_Data.txt`), checks every message with safety guardrails, routes AI calls through a resilient LiteLLM gateway (with caching and automatic fallbacks), and lets the app owner monitor performance in LangSmith.

> **New here?** Read [docs/flow.md](docs/flow.md) for a step-by-step walkthrough of how a question is answered, and [docs/architecture.md](docs/architecture.md) for a plain-English tour of the codebase.

> **Note:** This project is an AI assistant for AAJ Corporation HR guidance and does not replace official HR approvals or legal advice. For sensitive or official requests, contact `hr@aajcorp.com` or PeopleHub.

---

## Key Features

- **Bring-Your-Own-Keys (BYOK) Web App (`app.py`):** Visitors enter their own Groq, Jina AI, and Qdrant credentials in their browser session. Keys are never saved on the server.
- **Automatic Knowledge Base Setup:** If the selected Qdrant collection is new, the app automatically splits and embeds `data/HR_Data.txt` into it. Existing collections are reused right away.
- **LiteLLM Gateway (`hr_assistant/gateways.py`):**
  - **Automatic Fallbacks:** Uses Groq as the primary model and automatically falls back to free cross-provider models (Gemini / OpenRouter, if configured) or a backup Groq model if the primary hits rate limits or errors.
  - **Request Caching:** LiteLLM caches eligible model calls in memory (or Redis via `REDIS_URL`) for one hour. Calls with tools attached, including the main HR answer call, are not cached; eligible guardrail and evaluation judge calls can be.
  - **Retries & Cooldowns:** Retries failed calls and temporarily cools down unhealthy models.
  - **Live Stats:** Displays request counts, cache hits, fallbacks, and latency in the Streamlit sidebar.
- **AAJ Corporation HR Handbook (`data/HR_Data.txt`):** Covers hiring, ReferAAJ referrals, onboarding, probation, FlexWork hybrid/WFH rules, leave, holidays, payroll, expense reimbursements, health insurance, performance reviews, harassment reporting, and offboarding.
- **Safety Guardrails (`hr_assistant/guardrails.py`):** Checks both user questions and AI answers to block prompt injections and protect private employee data.
- **Owner-Side LangSmith Monitoring:** Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` on the server to monitor all usage in your LangSmith dashboard without exposing your key to visitors.
- **Sample Queries, CLI & Evaluation:** Includes clickable starter questions in Streamlit, an interactive CLI (`main.py`), and automated LangSmith evaluation (`evaluation.py`).

---

## Tech Stack

| Part | What It Uses |
|---|---|
| Web UI | Streamlit (`app.py`) |
| AI Gateway | LiteLLM (`hr_assistant/gateways.py`) — fallbacks, caching, retries |
| Chat & Eval Judge LLM | Groq `openai/gpt-oss-120b` (+ backup `llama-3.1-8b-instant` / optional Gemini & OpenRouter) |
| Safety Guardrail | Groq `openai/gpt-oss-safeguard-20b` |
| Embeddings | Jina AI `jina-embeddings-v4` |
| Vector Database | Qdrant Cloud or local Docker Qdrant |
| Monitoring & Eval | LangSmith & OpenEvals |

---

## Quick Start (Local)

### 1. Activate environment and install dependencies

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Optional `.env` file

Create a `.env` file in the project root if you want to run the CLI (`main.py`), evaluation (`evaluation.py`), or local LangSmith/fallback keys (never commit `.env` to Git):

```dotenv
# Needed for CLI (main.py) and Evaluation (evaluation.py)
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_CLUSTER_ENDPOINT=https://your-cluster.cloud.qdrant.io
QDRANT_COLLECTION_NAME=aaj-hr-assistant

# Optional: Cross-provider fallback keys & Redis cache
GEMINI_API_KEY=your_gemini_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
REDIS_URL=redis://localhost:6379

# Optional: Owner-side LangSmith monitoring
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=hr-assistant
```

### 3. Run the app

- **Web App (Streamlit):**
  ```powershell
  streamlit run app.py
  ```
- **Terminal CLI:**
  ```powershell
  python main.py
  ```
- **Automated Evaluation:**
  ```powershell
  python evaluation.py
  ```

---

## Run with Docker Compose (Microservices)

Start the Streamlit web app alongside a local Qdrant database container:

```powershell
docker compose up --build
```

Open `http://localhost:8501`. To use the local Docker Qdrant service in the UI, enter `http://qdrant:6333` as the Qdrant endpoint (with any placeholder key like `local-dev`), or enter your Qdrant Cloud details.

Optional CLI and evaluation containers:

```powershell
docker compose --profile cli run --rm hr-cli
docker compose --profile eval run --rm hr-eval
```

---

## Deploying to Render

1. Push your code to **GitHub** (`.env`, `myenv/`, and `logs/` are already ignored in `.gitignore`).
2. In Render, click **New +** -> **Web Service** and select your repository.
3. Set the build and start commands:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:**
     ```bash
     streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
     ```
4. Add **Environment Variables** in Render:
   - `LANGSMITH_TRACING=true`
   - `LANGSMITH_API_KEY=<your_langsmith_api_key>`
   - `LANGSMITH_PROJECT=hr-assistant`
   - *(Optional)* `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `REDIS_URL`
   - Leave `GROQ_API_KEY`, `JINA_API_KEY`, and `QDRANT_API_KEY` **unset** so each visitor uses their own keys in the UI.
5. Click **Create Web Service**.

---

## Project Structure

```text
.
├── app.py                    # BYOK Streamlit web app (Render-ready)
├── main.py                   # Interactive terminal CLI
├── evaluation.py             # LangSmith evaluation runner
├── Dockerfile                # Container image definition
├── docker-compose.yml        # Microservices setup (Qdrant + Web + CLI + Eval)
├── requirements.txt
├── docs/
│   ├── flow.md               # Step-by-step request flow guide
│   └── architecture.md       # Plain-English system architecture
├── data/
│   └── HR_Data.txt           # AAJ Corporation HR policy handbook
└── hr_assistant/
    ├── config.py             # Settings, models, and gateway constants
    ├── gateways.py           # LiteLLM gateway (fallbacks, caching, telemetry)
    ├── pipeline.py           # CLI & eval pipeline wiring
    ├── document_loader.py    # Loads HR_Data.txt
    ├── splitter.py           # Splits text into chunks
    ├── embeddings.py         # Jina embeddings wrapper
    ├── vector_store.py       # Qdrant Cloud / local vector store helpers
    ├── tools.py              # HR policy search tool
    ├── agent.py              # LangChain agent builder
    ├── guardrails.py         # Input & output safety checks
    ├── tracing.py            # LangSmith tracing logger
    ├── logger.py             # File + console logging
    └── run_eval.py           # Golden dataset & OpenEvals judges
```
