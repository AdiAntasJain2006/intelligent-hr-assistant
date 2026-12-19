"""Centralized LiteLLM gateway with ordered fallbacks, caching, cooldowns, and telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse

import litellm
from litellm import Cache, Router
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.utils import convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)

_CACHE_INIT_LOCK = threading.Lock()
_DEFAULT_GATEWAY_LOCK = threading.Lock()
_DEFAULT_GATEWAY: HRGateway | None = None


@dataclass
class GatewayStats:
    """Thread-safe telemetry counters for a gateway instance."""

    total_requests: int = 0
    cache_hits: int = 0
    fallbacks_triggered: int = 0
    errors: int = 0
    total_cost_usd: float = 0.0
    last_model_used: str = ""
    last_latency_ms: float = 0.0
    last_cache_hit: bool = False
    last_fallback_used: bool = False


def parse_guard_json(raw_text: str) -> dict[str, Any]:
    """Parse guardrail JSON even if a fallback model wraps it in markdown fences."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return json.loads(cleaned)


def _configure_litellm_cache(redis_url: str | None = None) -> str:
    """Configure LiteLLM in-memory cache by default, or Redis when REDIS_URL is set."""
    with _CACHE_INIT_LOCK:
        if redis_url:
            parsed = urlparse(redis_url)
            litellm.cache = Cache(
                type="redis",
                host=parsed.hostname or "localhost",
                port=str(parsed.port or 6379),
                password=parsed.password,
                ttl=config.GATEWAY_CACHE_TTL_SECONDS,
            )
            return "redis"

        litellm.cache = Cache(
            type="local",
            ttl=config.GATEWAY_CACHE_TTL_SECONDS,
        )
        return "local"


def _qualify_groq(model_name: str) -> str:
    return model_name if model_name.startswith("groq/") else f"groq/{model_name}"


def _build_router_config(
    *,
    groq_api_key: str,
    gemini_api_key: str | None = None,
    openrouter_api_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, list[str]]], dict[str, list[str]]]:
    """Build LiteLLM Router deployments and ordered fallback chains from available keys."""
    model_list: list[dict[str, Any]] = []
    fallbacks: list[dict[str, list[str]]] = []
    route_summary: dict[str, list[str]] = {}

    groups = {
        "hr-chat": {
            "primary": _qualify_groq(config.LLM_model),
            "groq_fallback": _qualify_groq(config.CHAT_FALLBACK_GROQ_MODEL),
            "allow_openrouter": True,
        },
        "hr-guard": {
            "primary": _qualify_groq(config.GUARD_MODEL_NAME),
            "groq_fallback": _qualify_groq(config.CHAT_FALLBACK_GROQ_MODEL),
            "allow_openrouter": False,
        },
        "hr-judge": {
            "primary": _qualify_groq(config.JUDGE_MODEL_NAME),
            "groq_fallback": _qualify_groq(config.CHAT_FALLBACK_GROQ_MODEL),
            "allow_openrouter": True,
        },
    }

    for group_name, spec in groups.items():
        primary_model = spec["primary"]
        model_list.append(
            {
                "model_name": group_name,
                "litellm_params": {
                    "model": primary_model,
                    "api_key": groq_api_key,
                },
            }
        )
        chain_models = [primary_model]
        fallback_names: list[str] = []

        if gemini_api_key:
            fb_name = f"{group_name}-gemini"
            model_list.append(
                {
                    "model_name": fb_name,
                    "litellm_params": {
                        "model": config.GEMINI_FALLBACK_MODEL,
                        "api_key": gemini_api_key,
                    },
                }
            )
            fallback_names.append(fb_name)
            chain_models.append(config.GEMINI_FALLBACK_MODEL)

        if openrouter_api_key and spec["allow_openrouter"]:
            fb_name = f"{group_name}-openrouter"
            model_list.append(
                {
                    "model_name": fb_name,
                    "litellm_params": {
                        "model": config.OPENROUTER_FALLBACK_MODEL,
                        "api_key": openrouter_api_key,
                    },
                }
            )
            fallback_names.append(fb_name)
            chain_models.append(config.OPENROUTER_FALLBACK_MODEL)

        groq_fb = spec["groq_fallback"]
        if groq_fb != primary_model:
            fb_name = f"{group_name}-groq-fallback"
            model_list.append(
                {
                    "model_name": fb_name,
                    "litellm_params": {
                        "model": groq_fb,
                        "api_key": groq_api_key,
                    },
                }
            )
            fallback_names.append(fb_name)
            chain_models.append(groq_fb)

        if fallback_names:
            fallbacks.append({group_name: fallback_names})
        route_summary[group_name] = chain_models

    return model_list, fallbacks, route_summary


class HRGateway:
    """In-process LiteLLM Router gateway with fallbacks, caching, cooldowns, and stats."""

    def __init__(
        self,
        *,
        groq_api_key: str,
        gemini_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        redis_url: str | None = None,
    ) -> None:
        if not groq_api_key:
            raise ValueError("Missing GROQ api key for HRGateway")

        self.cache_backend = _configure_litellm_cache(redis_url)
        model_list, fallbacks, self._route_summary = _build_router_config(
            groq_api_key=groq_api_key,
            gemini_api_key=gemini_api_key,
            openrouter_api_key=openrouter_api_key,
        )

        self.router = Router(
            model_list=model_list,
            fallbacks=fallbacks,
            routing_strategy="simple-shuffle",
            num_retries=config.GATEWAY_MAX_RETRIES,
            timeout=config.GATEWAY_TIMEOUT_SECONDS,
            allowed_fails=config.GATEWAY_ALLOWED_FAILS,
            cooldown_time=config.GATEWAY_COOLDOWN_SECONDS,
            cache_responses=True,
        )
        self._stats = GatewayStats()
        self._stats_lock = threading.Lock()

        logger.info(
            "Initialized HRGateway (cache=%s, routes=%s)",
            self.cache_backend,
            self._route_summary,
        )

    def get_route_summary(self) -> dict[str, list[str]]:
        """Return configured primary and fallback model chains without credentials."""
        return {k: list(v) for k, v in self._route_summary.items()}

    def get_stats(self) -> dict[str, Any]:
        """Return a snapshot of gateway telemetry metrics."""
        with self._stats_lock:
            data = asdict(self._stats)
        data["cache_backend"] = self.cache_backend
        return data

    def complete(
        self,
        model_group: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.5,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        stop: list[str] | None = None,
        no_cache: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        """Execute a routed completion with caching, fallback tracking, and telemetry."""
        should_cache = (not no_cache) and (temperature <= 0.5) and not tools
        kwargs: dict[str, Any] = {
            "model": model_group,
            "messages": messages,
            "temperature": temperature,
            "caching": should_cache,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format
        if stop:
            kwargs["stop"] = stop

        started = time.perf_counter()
        try:
            response = self.router.completion(**kwargs)
        except Exception:
            with self._stats_lock:
                self._stats.total_requests += 1
                self._stats.errors += 1
            logger.exception("HRGateway completion failed for group '%s'", model_group)
            raise

        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        hidden = getattr(response, "_hidden_params", None) or {}
        cache_hit = bool(hidden.get("cache_hit", False))
        used_model = getattr(response, "model", "") or ""
        primary_model = self._route_summary.get(model_group, [""])[0]
        primary_bare = primary_model.removeprefix("groq/")
        fallback_used = bool(
            used_model and used_model not in {primary_model, primary_bare}
        )

        cost_usd = 0.0
        if not cache_hit:
            try:
                cost_usd = float(litellm.completion_cost(completion_response=response) or 0.0)
            except Exception:
                cost_usd = 0.0

        with self._stats_lock:
            self._stats.total_requests += 1
            if cache_hit:
                self._stats.cache_hits += 1
            if fallback_used:
                self._stats.fallbacks_triggered += 1
            self._stats.total_cost_usd += cost_usd
            self._stats.last_model_used = used_model or primary_model
            self._stats.last_latency_ms = latency_ms
            self._stats.last_cache_hit = cache_hit
            self._stats.last_fallback_used = fallback_used

        if fallback_used:
            logger.warning(
                "HRGateway fallback triggered for '%s': primary='%s' -> used='%s' (%.1f ms)",
                model_group,
                primary_model,
                used_model,
                latency_ms,
            )
        else:
            logger.info(
                "HRGateway '%s' model='%s' cache_hit=%s latency=%.1fms cost=$%.6f",
                model_group,
                used_model or primary_model,
                cache_hit,
                latency_ms,
                cost_usd,
            )

        meta = {
            "gateway_group": model_group,
            "gateway_model": used_model or primary_model,
            "cache_hit": cache_hit,
            "fallback_used": fallback_used,
            "latency_ms": latency_ms,
            "cost_usd": cost_usd,
        }
        return response, meta

    def get_chat_model(self, temperature: float = 0.5) -> GatewayChatModel:
        """Return a LangChain chat model routed through the 'hr-chat' group."""
        return GatewayChatModel(
            gateway=self,
            model_group="hr-chat",
            temperature=temperature,
        )

    def get_guard_model(self) -> GatewayChatModel:
        """Return a LangChain chat model routed through the 'hr-guard' group."""
        return GatewayChatModel(
            gateway=self,
            model_group="hr-guard",
            temperature=0.0,
            max_tokens=1024,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    def get_judge_model(self) -> GatewayChatModel:
        """Return a LangChain chat model routed through the 'hr-judge' group."""
        return GatewayChatModel(
            gateway=self,
            model_group="hr-judge",
            temperature=0.0,
        )


class GatewayChatModel(BaseChatModel):
    """LangChain BaseChatModel adapter backed by HRGateway (LiteLLM Router)."""

    gateway: Any = Field(exclude=True)
    model_group: str = "hr-chat"
    temperature: float = 0.5
    max_tokens: int | None = None
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    bound_tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None

    @property
    def _llm_type(self) -> str:
        return "litellm-gateway"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_group": self.model_group,
            "temperature": self.temperature,
        }

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> GatewayChatModel:
        """Bind LangChain tools as OpenAI-formatted tool schemas."""
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        return self.model_copy(
            update={
                "bound_tools": formatted_tools,
                "tool_choice": tool_choice,
            }
        )

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        openai_messages = convert_to_openai_messages(messages)
        if not isinstance(openai_messages, list):
            openai_messages = [openai_messages]

        response_format = kwargs.get("response_format") or self.model_kwargs.get("response_format")
        no_cache = bool(kwargs.get("no_cache", False))

        raw_response, meta = self.gateway.complete(
            self.model_group,
            openai_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            tools=self.bound_tools,
            tool_choice=self.tool_choice,
            response_format=response_format,
            stop=stop,
            no_cache=no_cache,
        )

        choice = raw_response.choices[0]
        msg = choice.message
        content = getattr(msg, "content", None) or ""

        parsed_tool_calls: list[ToolCall] = []
        raw_tool_calls = getattr(msg, "tool_calls", None) or []
        for idx, tc in enumerate(raw_tool_calls):
            fn = getattr(tc, "function", None)
            name = getattr(fn, "name", "") if fn else ""
            raw_args = getattr(fn, "arguments", "{}") if fn else "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                args = {"raw": raw_args}
            parsed_tool_calls.append(
                ToolCall(
                    name=name,
                    args=args,
                    id=getattr(tc, "id", None) or f"call_{idx}",
                )
            )

        usage_obj = getattr(raw_response, "usage", None)
        usage_meta = None
        if usage_obj is not None:
            usage_meta = UsageMetadata(
                input_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(usage_obj, "total_tokens", 0) or 0),
            )

        ai_message = AIMessage(
            content=content,
            tool_calls=parsed_tool_calls,
            usage_metadata=usage_meta,
            response_metadata=meta,
        )
        return ChatResult(generations=[ChatGeneration(message=ai_message)])


def get_default_gateway() -> HRGateway:
    """Return the process-wide HRGateway configured from config/.env (for CLI & eval)."""
    global _DEFAULT_GATEWAY
    with _DEFAULT_GATEWAY_LOCK:
        if _DEFAULT_GATEWAY is None:
            _DEFAULT_GATEWAY = HRGateway(
                groq_api_key=config.groq_api_key or "",
                gemini_api_key=config.gemini_api_key,
                openrouter_api_key=config.openrouter_api_key,
                redis_url=config.redis_url,
            )
        return _DEFAULT_GATEWAY


def create_session_gateway(groq_api_key: str) -> HRGateway:
    """Create an isolated HRGateway for a Streamlit browser session (BYOK + optional server fallbacks)."""
    return HRGateway(
        groq_api_key=groq_api_key,
        gemini_api_key=config.gemini_api_key,
        openrouter_api_key=config.openrouter_api_key,
        redis_url=config.redis_url,
    )


def get_gateway_stats(gateway: HRGateway | None = None) -> dict[str, Any]:
    """Return telemetry stats for the given gateway or default gateway."""
    target = gateway or get_default_gateway()
    return target.get_stats()
