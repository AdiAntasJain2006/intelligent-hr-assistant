# How a question gets answered

This guide follows a request through the AAJ Corporation HR Assistant, from setup to the final answer.

## Request flow

```mermaid
flowchart TD
    Start["User connects the app"] --> Setup["Set up policy search"]
    Setup --> Ask["User asks a question"]
    Ask --> InputCheck["Input safety check"]
    InputCheck -->|"Blocked or check fails"| Refuse["Show a refusal"]
    InputCheck -->|"Approved"| Agent["HR agent processes the question"]
    Agent --> Search["Search up to five matching handbook chunks"]
    Search --> Model["Gateway calls a chat model"]
    Model -. "Fallback if needed and configured" .-> Backup["Configured fallback model"]
    Model --> OutputCheck["Output safety check"]
    Backup --> OutputCheck
    OutputCheck -->|"Blocked or check fails"| Refuse
    OutputCheck -->|"Approved"| Answer["Show the answer"]
    Answer -. "If enabled" .-> Trace["LangSmith trace"]
```

## 1. Connect the web app

In `app.py`, the user provides:

- A **Groq API key** for chat and safety checks.
- A **Jina AI API key** for creating and querying embeddings.
- A **Qdrant URL, API key, and collection name** for policy search.

The app checks the Groq key, then creates a gateway for the Streamlit session. Optional Gemini and OpenRouter fallback keys, plus `REDIS_URL`, come from the server environment. The entered credentials are kept with the active Streamlit session and are not written to project files.

## 2. Prepare the policy search collection

The app checks whether the selected Qdrant collection exists.

- **If it exists and rebuild is off:** the app connects to it and does not upload the handbook again.
- **If it does not exist, or rebuild is on:** the app loads `data/HR_Data.txt`, splits it into overlapping 500-character chunks, embeds the chunks with Jina AI, and writes them to the selected collection.

The collection must be compatible with the embedding model and expected vector configuration for search to work.

## 3. Check the question

For each user message, the app asks the gateway's guardrail model to apply the input safety policy. The guardrail call is itself an AI request. If the model flags the message or the check fails, the app shows a refusal and does not run the HR agent.

## 4. Search the handbook and draft an answer

If the input passes, the agent processes the question and uses `search_hr_policy` to retrieve up to five relevant chunks from Qdrant. The agent receives the search results and drafts a response using the AAJ HR instructions and conversation history.

The agent's model request includes a search tool. Because tool requests are excluded from gateway caching, the agent's chat request is not served from the response cache.

## 5. Route model calls through the gateway

`hr_assistant/gateways.py` sends the request through a LiteLLM Router group. The configured Groq model is primary. When available, Gemini and (for chat and judge groups) OpenRouter are configured as fallbacks; a backup Groq model is also configured when it differs from the primary. Router retries, timeouts, and cooldowns use the values in `hr_assistant/config.py`.

The gateway cache has a one-hour TTL. It is eligible for requests at temperature 0.5 or lower that have no attached tools, unless caching is disabled. This mainly applies to guardrail and judge requests. The cache uses local memory by default or Redis when `REDIS_URL` is configured.

## 6. Check and show the answer

The guardrail model checks the draft answer against the output safety policy. If the check blocks it or fails, the app shows a refusal. Otherwise, it displays the answer in the chat.

When server-side LangSmith tracing is enabled with `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`, the web app records a trace for the turn. The app sidebar also shows gateway request, cache, fallback, and error counters for the current session.

## CLI and evaluation

The command-line flow uses `hr_assistant/pipeline.py` and the shared guardrail and gateway helpers. The evaluation runner uses the gateway's judge model. These entry points read their credentials and optional LangSmith settings from the process environment, commonly loaded from a local `.env` file.
