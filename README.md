# AAJ Corporation — HR Policy Assistant

An AI-powered **Bring-Your-Own-Keys (BYOK)** HR Assistant for **AAJ Corporation**, built with **Streamlit**, **LangChain**, **Groq**, **Jina AI Embeddings**, **Qdrant Cloud**, and **LangSmith**.

Visitors can use the deployed web application with **their own** Groq, Jina AI, and Qdrant Cloud credentials while the assistant grounds answers in AAJ Corporation's HR Policy Handbook (`data/HR_Data.txt`), enforces input/output safety guardrails, and logs model telemetry to the owner's LangSmith project.

> **Important:** This project is an AI demonstration for AAJ Corporation HR workflows and is not a substitute for official HR approvals or legal advice. Confirm sensitive, disputed, or exception-based matters through PeopleHub or authorized HR personnel (`hr@aajcorp.com`).

---

## Features

- **Bring-Your-Own-Keys (BYOK) Web App (`app.py`)**: Visitors connect using their own `GROQ_API_KEY`, `JINA_API_KEY`, and `QDRANT_API_KEY` / cluster endpoint. Credentials live strictly in the user's browser session and are never stored on the server.
- **Automatic Qdrant Collection Setup**: If a visitor's Qdrant collection does not exist yet, the app automatically loads, chunks, embeds, and indexes `data/HR_Data.txt` into their Qdrant Cloud account. Existing collections are reused (with an optional rebuild toggle).
- **AAJ Corporation Knowledge Base (`data/HR_Data.txt`)**: Comprehensive policy coverage including recruitment & ReferAAJ bonuses, onboarding & probation, working hours & FlexWork hybrid/WFH rules, leave & holidays, payroll & expense reimbursements, health insurance & benefits, performance reviews, harassment/ICC/SpeakUp reporting, and resignation/offboarding.
- **Input & Output Safety Guardrails**: Screens both incoming questions and outgoing answers with `openai/gpt-oss-safeguard-20b` to block prompt injections, private data leaks, and unsafe responses.
- **First-Time User Sample Queries**: Built-in categorized starter questions on the welcome screen, empty chat view, and sidebar so new users can test the assistant with one click.
- **Owner-Side LangSmith Monitoring**: When configured via server environment variables (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`), every visitor turn is traced in the owner's LangSmith project without exposing the LangSmith key in the UI.
- **CLI & Automated Evaluation**: Includes an interactive CLI (`main.py`) and a LangSmith + OpenEvals evaluation suite (`evaluation.py`).

---

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit (`app.py`) |
| Chat LLM | Groq — `openai/gpt-oss-120b` |
| Safety Guardrail | Groq — `openai/gpt-oss-safeguard-20b` |
| Embeddings | Jina AI — `jina-embeddings-v4` |
| Vector Database | Qdrant Cloud (`langchain-qdrant`, `qdrant-client`) |
| Agent Framework | LangChain (`langchain.agents.create_agent`) |
| Observability & Eval | LangSmith & OpenEvals |

---

## How It Works

1. A user opens the Streamlit app and enters their **Groq**, **Jina AI**, and **Qdrant Cloud** credentials.
2. The app validates the keys and checks the user's Qdrant collection:
   - **New collection**: Loads `data/HR_Data.txt`, splits it into overlapping chunks (`chunk_size=500`, `chunk_overlap=50`), embeds them via Jina AI, and uploads them to the user's Qdrant Cloud cluster.
   - **Existing collection**: Connects directly without re-embedding (unless rebuild is checked).
3. When the user asks a question:
   - **Input Guardrail** checks the prompt for injection, system-prompt extraction, or private employee data requests.
   - **HR Agent** retrieves the top 5 matching chunks from Qdrant and generates a grounded AAJ Corporation policy answer.
   - **Output Guardrail** verifies the answer before displaying it.
   - **LangSmith** (if enabled by the owner on the server) records the end-to-end trace.

---

## Local Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure `.env` (optional for Streamlit UI, required for CLI / Evaluation / LangSmith)

Create a `.env` file in the project root (never commit `.env` to Git):

```dotenv
# Required for CLI (main.py) and Evaluation (evaluation.py)
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_CLUSTER_ENDPOINT=https://your-cluster.cloud.qdrant.io
QDRANT_COLLECTION_NAME=aaj-hr-assistant

# Optional: Owner-side LangSmith monitoring
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=hr-assistant
```

---

## Running Locally

### Start the Streamlit Web App

```powershell
streamlit run app.py
```

Open `http://localhost:8501`, enter your Groq, Jina AI, and Qdrant Cloud credentials in the setup form, and click **Connect & Launch Assistant**.

### Start the Interactive CLI

```powershell
python main.py
```

### Run LangSmith Evaluation

```powershell
python evaluation.py
```

---

## Deploying to Render

1. Push this repository to **GitHub** (ensure `.env`, `myenv/`, and `logs/` are ignored via `.gitignore`).
2. In the **Render Dashboard**, click **New +** -> **Web Service** and connect your GitHub repository.
3. Configure the service settings:
   - **Runtime**: `Python 3`
   - **Build Command**:
     ```bash
     pip install -r requirements.txt
     ```
   - **Start Command**:
     ```bash
     streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
     ```
4. Under **Environment Variables** on Render:
   - Add your LangSmith monitoring variables if you want to track visitor usage:
     - `LANGSMITH_TRACING=true`
     - `LANGSMITH_API_KEY=<your_langsmith_api_key>`
     - `LANGSMITH_PROJECT=hr-assistant`
   - Leave `GROQ_API_KEY`, `JINA_API_KEY`, and `QDRANT_API_KEY` **unset** on Render so every visitor uses their own credentials in the app.
5. Click **Create Web Service** to deploy.

---

## Project Structure

```text
.
├── app.py                    # BYOK Streamlit web interface (Render-ready)
├── main.py                   # Interactive CLI demo
├── evaluation.py             # LangSmith evaluation entry point
├── requirements.txt
├── .gitignore
├── data/
│   └── HR_Data.txt           # AAJ Corporation HR knowledge base
└── hr_assistant/
    ├── config.py             # Model names, chunking, and env configuration
    ├── pipeline.py           # CLI/eval pipeline wiring
    ├── document_loader.py    # Document loader
    ├── splitter.py           # Recursive text chunker
    ├── embeddings.py         # Jina embeddings wrapper
    ├── vector_store.py       # Qdrant Cloud helpers
    ├── tools.py              # HR policy search tool
    ├── agent.py              # LangChain agent builder
    ├── guardrails.py         # Input & output safety classifiers
    ├── tracing.py            # LangSmith tracing status logger
    ├── logger.py             # Rotating file + console logger
    └── run_eval.py           # Golden dataset & OpenEvals judges
```

---

## Configuration Notes

Model names (`openai/gpt-oss-120b`, `openai/gpt-oss-safeguard-20b`, `jina-embeddings-v4`), chunking parameters (`chunk_size=500`, `chunk_overlap=50`), and retrieval count (`top_k=5`) are configured in `hr_assistant/config.py`.
