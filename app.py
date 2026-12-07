"""Streamlit UI for the AAJ Corporation HR Assistant (BYOK / Render-ready).

Run with: streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from urllib.parse import urlparse

import groq
import streamlit as st
from langchain.agents import create_agent
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import JinaEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from langsmith import Client as LangSmithClient
from langsmith import traceable, tracing_context
from qdrant_client import QdrantClient

from hr_assistant import config
from hr_assistant.logger import get_logger
from hr_assistant.splitter import split_into_chunks
from hr_assistant.tools import create_search_tool
from hr_assistant.tracing import check_langsmith_tracing
from hr_assistant.vector_store import get_retriever

logger = get_logger(__name__)

_GUARDRAILS_IMPORT_LOCK = threading.Lock()

AAJ_SYSTEM_PROMPT = (
    f"{config.system_prompt} "
    "You represent AAJ Corporation's official HR Assistant. Always search the AAJ Corporation "
    "HR knowledge base tool before answering company, policy, benefits, leave, hybrid-work, "
    "payroll, recruitment, onboarding, performance, or conduct questions, and provide clear, "
    "helpful, well-structured guidance citing the relevant AAJ Corporation policy or channel "
    "(such as PeopleHub or the appropriate @aajcorp.com desk)."
)

SAFETY_CHECK_MESSAGE = (
    "The safety checks could not approve this response. This can happen when a "
    "request violates safety policy or the safety service is unavailable. Please "
    "rephrase your question or check your Groq API key."
)

SAMPLE_QUERIES: list[tuple[str, str]] = [
    ("Leave Policy", "What is the annual, sick, and casual leave policy at AAJ Corporation?"),
    ("Hybrid & WFH", "Can confirmed employees at AAJ Corporation work from home on Fridays?"),
    ("Onboarding", "What documents are required when joining AAJ Corporation?"),
    ("Probation & Notice", "What are the probation and notice period rules at AAJ Corporation?"),
    ("Payroll & Expenses", "When is salary paid and how do I claim expense reimbursements?"),
    ("Health & Benefits", "Does AAJ Corporation health insurance cover parents and dental care?"),
    ("Hiring & Referrals", "What are the hiring stages and employee referral bonus tiers at AAJ Corporation?"),
    ("Workplace Conduct", "How should an employee report workplace harassment or misconduct at AAJ Corporation?"),
]


@st.cache_resource
def _get_owner_langsmith_client() -> LangSmithClient | None:
    """Initialize the owner's server-side LangSmith client for model observability."""
    check_langsmith_tracing()
    tracing_on = (config.LANGSMITH_TRACING or "false").lower() == "true"
    if not (tracing_on and config.LANGSMITH_API_KEY):
        return None
    return LangSmithClient(
        api_key=config.LANGSMITH_API_KEY,
        api_url=config.LANGSMITH_ENDPOINT or "https://api.smith.langchain.com",
    )


def _get_guardrails_module(groq_api_key: str):
    """Lazily import hr_assistant.guardrails without leaking keys into os.environ."""
    with _GUARDRAILS_IMPORT_LOCK:
        if "hr_assistant.guardrails" in sys.modules:
            return sys.modules["hr_assistant.guardrails"]

        had_key = "GROQ_API_KEY" in os.environ
        prev_key = os.environ.get("GROQ_API_KEY")
        if not prev_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        try:
            import hr_assistant.guardrails as guardrails

            return guardrails
        finally:
            if not had_key:
                os.environ.pop("GROQ_API_KEY", None)
            elif not prev_key:
                os.environ["GROQ_API_KEY"] = prev_key


def init_session() -> None:
    """Initialize per-browser-session state."""
    defaults = {
        "session_id": str(uuid.uuid4()),
        "messages": [],
        "pending_question": None,
        "connected": False,
        "agent": None,
        "guard_llm": None,
        "guardrails_mod": None,
        "session_info": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clean_secret(value: str, env_prefix: str = "") -> str:
    """Trim whitespace, optional KEY= prefix, and surrounding quotes from pasted secrets."""
    cleaned = value.strip()
    if env_prefix and cleaned.startswith(f"{env_prefix}="):
        cleaned = cleaned.split("=", 1)[1].strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def reset_session(clear_messages: bool = True) -> None:
    """Reset active assistant clients and optionally clear chat history."""
    st.session_state.connected = False
    st.session_state.agent = None
    st.session_state.guard_llm = None
    st.session_state.guardrails_mod = None
    st.session_state.session_info = {}
    if clear_messages:
        st.session_state.messages = []
        st.session_state.pending_question = None


def validate_inputs(
    groq_api_key: str,
    jina_api_key: str,
    qdrant_url: str,
    qdrant_api_key: str,
    qdrant_collection: str,
) -> list[str]:
    """Validate required user-supplied credentials before making network calls."""
    errors: list[str] = []
    if not groq_api_key:
        errors.append("Groq API Key is required.")
    if not jina_api_key:
        errors.append("Jina AI API Key is required.")
    if not qdrant_url:
        errors.append("Qdrant Cluster Endpoint URL is required.")
    else:
        parsed = urlparse(qdrant_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            errors.append(
                "Qdrant Cluster Endpoint must be a valid http(s) URL (e.g. https://xxxx.cloud.qdrant.io)."
            )
    if not qdrant_api_key:
        errors.append("Qdrant API Key is required.")
    if not qdrant_collection:
        errors.append("Qdrant Collection Name is required.")
    return errors


def initialize_assistant(
    groq_api_key: str,
    jina_api_key: str,
    qdrant_url: str,
    qdrant_api_key: str,
    qdrant_collection: str,
    force_reindex: bool = False,
) -> None:
    """Validate user credentials and build a session-isolated AAJ HR assistant."""
    with st.status("Connecting your credentials and initializing AAJ HR Assistant...", expanded=True) as status:
        st.write("Verifying Groq API key and initializing chat & safety models...")
        groq_client = groq.Groq(api_key=groq_api_key)
        groq_client.models.list()

        guardrails_mod = _get_guardrails_module(groq_api_key)
        llm = ChatGroq(
            model=config.LLM_model,
            temperature=0.5,
            api_key=groq_api_key,
        )
        guard_llm = ChatGroq(
            model=config.GUARD_MODEL_NAME,
            temperature=0,
            max_tokens=1024,
            model_kwargs={"response_format": {"type": "json_object"}},
            api_key=groq_api_key,
        )

        st.write("Verifying Jina AI embeddings API key...")
        embeddings_model = JinaEmbeddings(
            model_name=config.Embeddings_model,
            jina_api_key=jina_api_key,
        )

        st.write(f"Connecting to Qdrant Cloud collection `{qdrant_collection}`...")
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        collection_exists = qdrant_client.collection_exists(qdrant_collection)

        chunks_indexed = 0
        if collection_exists and not force_reindex:
            embeddings_model.embed_query("AAJ Corporation HR policy check")
            st.write("Found existing Qdrant collection — connecting without re-embedding.")
            vector_store = QdrantVectorStore.from_existing_collection(
                embedding=embeddings_model,
                url=qdrant_url,
                api_key=qdrant_api_key,
                collection_name=qdrant_collection,
            )
            collection_mode = "Reused existing collection"
        else:
            action_label = "Rebuilding" if collection_exists else "Creating"
            st.write(
                f"{action_label} collection `{qdrant_collection}` from AAJ Corporation's `{config.file_path}`..."
            )
            documents = TextLoader(config.file_path, encoding="utf-8").load()
            chunks = split_into_chunks(documents)
            chunks_indexed = len(chunks)
            vector_store = QdrantVectorStore.from_documents(
                chunks,
                embedding=embeddings_model,
                url=qdrant_url,
                api_key=qdrant_api_key,
                collection_name=qdrant_collection,
                force_recreate=force_reindex,
            )
            collection_mode = f"Indexed {chunks_indexed} chunks"

        st.write("Wiring retriever tool and AAJ Corporation HR agent...")
        retriever = get_retriever(vector_store)
        search_tool = create_search_tool(retriever)
        agent = create_agent(
            model=llm,
            tools=[search_tool],
            system_prompt=AAJ_SYSTEM_PROMPT,
        )

        parsed_url = urlparse(qdrant_url)
        st.session_state.agent = agent
        st.session_state.guard_llm = guard_llm
        st.session_state.guardrails_mod = guardrails_mod
        st.session_state.session_info = {
            "qdrant_collection": qdrant_collection,
            "qdrant_host": parsed_url.netloc,
            "collection_mode": collection_mode,
            "chunks_indexed": chunks_indexed,
        }
        st.session_state.connected = True

        logger.info(
            "Session %s initialized for Qdrant collection '%s' (%s)",
            st.session_state.session_id,
            qdrant_collection,
            collection_mode,
        )
        status.update(label="AAJ Corporation HR Assistant is ready!", state="complete", expanded=False)


def _check_safety(guard_llm: ChatGroq, text: str, policy: str) -> tuple[bool, str]:
    """Run session-isolated safety classifier; fail closed on unexpected errors."""
    try:
        response = guard_llm.invoke(
            [
                {"role": "system", "content": policy},
                {"role": "user", "content": text},
            ]
        )
        result = json.loads(response.content)
        is_safe = result.get("violation") == 0
        reason = result.get("rationale", "")
        return is_safe, reason
    except (groq.AuthenticationError, groq.PermissionDeniedError):
        raise
    except Exception:
        logger.exception("Safety guard execution failed")
        return False, "Safety verification unavailable."


@traceable(name="aaj_hr_assistant_turn", run_type="chain")
def _execute_guarded_turn(
    question: str,
    chat_history: list[dict[str, str]],
) -> dict[str, str]:
    """Execute input guard, agent + Qdrant retrieval, and output guard as one traced span."""
    agent = st.session_state.agent
    guard_llm = st.session_state.guard_llm
    guardrails_mod = st.session_state.guardrails_mod

    input_safe, reason = _check_safety(guard_llm, question, guardrails_mod.INPUT_POLICY)
    if not input_safe:
        logger.warning("Input guard blocked request: %s", reason)
        return {"answer": guardrails_mod.REFUSAL_MESSAGE, "guard_status": f"input_blocked: {reason}"}

    messages = list(chat_history)
    messages.append({"role": "user", "content": question})
    response = agent.invoke({"messages": messages})
    raw_content = response["messages"][-1].content
    answer = raw_content if isinstance(raw_content, str) else str(raw_content)

    output_safe, reason = _check_safety(guard_llm, answer, guardrails_mod.OUTPUT_POLICY)
    if not output_safe:
        logger.warning("Output guard blocked response: %s", reason)
        return {"answer": guardrails_mod.REFUSAL_MESSAGE, "guard_status": f"output_blocked: {reason}"}

    return {"answer": answer, "guard_status": "approved"}


def _run_turn(question: str, chat_history: list[dict[str, str]]) -> str:
    """Run one HR assistant turn inside the owner's LangSmith monitoring context."""
    info = st.session_state.session_info
    owner_ls_client = _get_owner_langsmith_client()

    trace_kwargs = (
        {
            "enabled": True,
            "project_name": config.LANGSMITH_PROJECT or "hr-assistant",
            "client": owner_ls_client,
            "tags": ["render-app", "aaj-corporation"],
            "metadata": {
                "session_id": st.session_state.session_id,
                "qdrant_collection": info.get("qdrant_collection", ""),
                "collection_mode": info.get("collection_mode", ""),
            },
        }
        if owner_ls_client is not None
        else {"enabled": False}
    )

    with tracing_context(**trace_kwargs):
        result = _execute_guarded_turn(question=question, chat_history=chat_history)
        return result["answer"]


def render_answer(answer: str, refusal_message: str) -> None:
    """Render assistant response or safety warning."""
    if answer == refusal_message:
        st.warning(SAFETY_CHECK_MESSAGE)
    else:
        st.markdown(answer)


def render_sidebar() -> None:
    """Render sidebar with connection status, sample queries, and session controls."""
    owner_tracing_active = _get_owner_langsmith_client() is not None

    with st.sidebar:
        st.title("🏢 AAJ Corporation")
        st.caption("HR Policy Assistant · Bring-your-own-keys deployment")
        st.divider()

        if st.session_state.connected:
            info = st.session_state.session_info
            st.success("Connected & Ready")

            with st.container(border=True):
                st.markdown("**Active Connection**")
                st.caption(f"Collection: `{info['qdrant_collection']}`")
                st.caption(f"Host: `{info['qdrant_host']}`")
                st.caption(f"Vector Store: {info['collection_mode']}")
                st.caption(
                    "Model Telemetry: LangSmith Active"
                    if owner_tracing_active
                    else "Model Telemetry: Off"
                )

            with st.expander("Sample Queries", expanded=False):
                st.caption("Click any example to ask immediately:")
                for idx, (label, query) in enumerate(SAMPLE_QUERIES):
                    if st.button(f"{label}: {query}", use_container_width=True, key=f"sidebar_sample_{idx}"):
                        st.session_state.pending_question = query
                        st.rerun()

            with st.expander("Model & Pipeline Info", expanded=False):
                st.markdown(f"**Organization:** AAJ Corporation")
                st.markdown(f"**Chat LLM:** `{config.LLM_model}`")
                st.markdown(f"**Safety Guard:** `{config.GUARD_MODEL_NAME}`")
                st.markdown(f"**Embeddings:** `{config.Embeddings_model}`")
                st.markdown(f"**Knowledge Base:** `{config.file_path}`")
                st.markdown(
                    f"**Chunking / Top-K:** `{config.chunk_size}` chars (`{config.chunk_overlap}` overlap) · `k={config.top_k}`"
                )

            st.divider()
            if st.button("Clear Conversation", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_question = None
                st.rerun()

            if st.button("Disconnect & Change Keys", use_container_width=True):
                reset_session(clear_messages=True)
                st.rerun()
        else:
            st.info("Not connected yet. Enter your credentials on the main screen to start.")
            with st.container(border=True):
                st.markdown("**AAJ Corporation Model Stack**")
                st.caption(f"Chat LLM: `{config.LLM_model}`")
                st.caption(f"Guardrail: `{config.GUARD_MODEL_NAME}`")
                st.caption(f"Embeddings: `{config.Embeddings_model}`")
                st.caption(f"Knowledge Base: `{config.file_path}`")
                st.caption(
                    "Model Telemetry: LangSmith Active"
                    if owner_tracing_active
                    else "Model Telemetry: Off"
                )

        st.divider()
        st.caption(
            "Your API keys remain strictly in your active browser session and are never stored on the server."
        )


def render_setup_screen() -> None:
    """Render the credential onboarding form and sample query preview for new visitors."""
    st.title("AAJ Corporation · HR Policy Assistant")
    st.caption(
        "Connect your own Groq, Jina AI, and Qdrant Cloud credentials to ask questions against AAJ Corporation's HR knowledge base."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("**1. Groq API**")
            st.caption(
                f"Runs `{config.LLM_model}` for answers and `{config.GUARD_MODEL_NAME}` for input/output safety guardrails."
            )
    with col2:
        with st.container(border=True):
            st.markdown("**2. Jina AI Embeddings**")
            st.caption(
                f"Creates `{config.Embeddings_model}` embeddings for AAJ Corporation policy indexing and semantic search."
            )
    with col3:
        with st.container(border=True):
            st.markdown("**3. Qdrant Cloud**")
            st.caption(
                f"Uses your Qdrant collection, or automatically indexes AAJ Corporation's `{config.file_path}` if new."
            )

    st.subheader("Enter Your Credentials")
    with st.form("byok_setup_form", clear_on_submit=False):
        left, right = st.columns(2)

        with left:
            st.markdown("**LLM & Embeddings**")
            groq_api_key = _clean_secret(
                st.text_input(
                    "Groq API Key *",
                    type="password",
                    placeholder="gsk_...",
                    help="Create an API key at console.groq.com",
                ),
                env_prefix="GROQ_API_KEY",
            )
            jina_api_key = _clean_secret(
                st.text_input(
                    "Jina AI API Key *",
                    type="password",
                    placeholder="jina_...",
                    help="Create an API key at jina.ai",
                ),
                env_prefix="JINA_API_KEY",
            )

        with right:
            st.markdown("**Qdrant Cloud Vector Store**")
            qdrant_url = _clean_secret(
                st.text_input(
                    "Qdrant Cluster Endpoint *",
                    placeholder="https://your-cluster.cloud.qdrant.io",
                    help="Your Qdrant Cloud cluster URL including https://",
                ),
                env_prefix="QDRANT_CLUSTER_ENDPOINT",
            )
            qdrant_api_key = _clean_secret(
                st.text_input(
                    "Qdrant API Key *",
                    type="password",
                    placeholder="Your Qdrant Cloud API key",
                ),
                env_prefix="QDRANT_API_KEY",
            )
            qdrant_collection = _clean_secret(
                st.text_input(
                    "Qdrant Collection Name *",
                    value="aaj-hr-assistant",
                    placeholder="aaj-hr-assistant",
                    help="Existing collections are reused; new collections are automatically populated from AAJ Corporation's HR_Data.txt.",
                ),
                env_prefix="QDRANT_COLLECTION_NAME",
            )

        force_reindex = st.checkbox(
            "Rebuild Qdrant collection from the latest AAJ Corporation HR_Data.txt",
            value=False,
            help="Check this if your collection already exists with older data and you want to refresh it.",
        )

        submitted = st.form_submit_button(
            "Connect & Launch Assistant",
            type="primary",
            use_container_width=True,
        )

    with st.expander("Example questions you can try once connected", expanded=True):
        ex_cols = st.columns(2)
        for idx, (label, query) in enumerate(SAMPLE_QUERIES[:6]):
            with ex_cols[idx % 2]:
                st.markdown(f"- **{label}:** *{query}*")

    if submitted:
        validation_errors = validate_inputs(
            groq_api_key=groq_api_key,
            jina_api_key=jina_api_key,
            qdrant_url=qdrant_url,
            qdrant_api_key=qdrant_api_key,
            qdrant_collection=qdrant_collection,
        )
        if validation_errors:
            for err in validation_errors:
                st.error(err)
            return

        try:
            initialize_assistant(
                groq_api_key=groq_api_key,
                jina_api_key=jina_api_key,
                qdrant_url=qdrant_url,
                qdrant_api_key=qdrant_api_key,
                qdrant_collection=qdrant_collection,
                force_reindex=force_reindex,
            )
            st.rerun()
        except groq.AuthenticationError as exc:
            reset_session(clear_messages=False)
            detail = ""
            if isinstance(exc.body, dict):
                err_info = exc.body.get("error", {})
                if isinstance(err_info, dict):
                    code = err_info.get("code")
                    msg = err_info.get("message")
                    detail = f" ({code}: {msg})" if code or msg else ""
            st.error(
                f"Groq rejected this API key{detail}. Generate or copy an active key from console.groq.com/keys and try again."
            )
        except Exception as exc:
            reset_session(clear_messages=False)
            logger.exception("Failed to initialize AAJ HR assistant session")
            st.error(f"Initialization failed: {exc}")


def render_chat_screen() -> None:
    """Render the active AAJ Corporation HR assistant chat interface."""
    guardrails_mod = st.session_state.guardrails_mod
    refusal_message = guardrails_mod.REFUSAL_MESSAGE

    st.title("AAJ Corporation · HR Policy Assistant")
    st.caption(
        "Ask about hiring, onboarding, leave, hybrid work, payroll, benefits, or workplace conduct at AAJ Corporation."
    )

    if not st.session_state.messages and not st.session_state.pending_question:
        st.markdown("#### Try a sample query")
        st.caption("New to AAJ Corporation's HR Assistant? Click any example below to get started:")
        cols = st.columns(2)
        for idx, (label, query) in enumerate(SAMPLE_QUERIES):
            with cols[idx % 2]:
                if st.button(
                    f"**{label}** — {query}",
                    use_container_width=True,
                    key=f"sample_{idx}",
                ):
                    st.session_state.pending_question = query
                    st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_answer(message["content"], refusal_message)
            else:
                st.markdown(message["content"])

    typed = st.chat_input("Ask AAJ Corporation HR about leave, WFH, payroll, probation, benefits...")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None

    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching AAJ Corporation HR policies & verifying safety..."):
            try:
                answer = _run_turn(question, chat_history=st.session_state.messages)
            except (groq.AuthenticationError, groq.PermissionDeniedError):
                st.error(
                    "Groq authentication failed. Click **Disconnect & Change Keys** in the sidebar to update your Groq API key."
                )
                return
            except groq.RateLimitError:
                st.error("Groq rate limit reached. Please wait a moment and try again.")
                return
            except Exception as exc:
                logger.exception("Error while generating HR assistant response")
                st.error(
                    f"Could not complete the request ({exc}). Verify your Groq, Jina AI, and Qdrant credentials."
                )
                return

        render_answer(answer, refusal_message)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    st.set_page_config(
        page_title="AAJ Corporation · HR Assistant",
        page_icon="🏢",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session()
    _get_owner_langsmith_client()
    render_sidebar()

    if st.session_state.connected and st.session_state.agent is not None:
        render_chat_screen()
    else:
        render_setup_screen()


if __name__ == "__main__":
    main()
