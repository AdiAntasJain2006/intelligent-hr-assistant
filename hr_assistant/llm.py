"""Step 6: connect to the LLM (the "brain" of the assistant) via the LiteLLM gateway."""

from hr_assistant.gateways import get_default_gateway
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def get_llm():
    """Return the routed chat model backed by HRGateway (LiteLLM)."""
    logger.info("Initializing LLM via LiteLLM HRGateway")
    return get_default_gateway().get_chat_model(temperature=0.5)
