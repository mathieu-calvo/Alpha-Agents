"""Provider-agnostic LLM abstraction.

The `LLMProvider` Protocol lets every agent in this project speak to OpenAI,
Anthropic, or Google with identical calling code. Adapters translate the shared
types below into each SDK's native format and back.
"""

from alpha_agents.providers.base import (
    ChatResponse,
    LLMProvider,
    Message,
    ModelTier,
    StreamEvent,
    ToolCall,
    ToolDefinition,
    Usage,
)
from alpha_agents.providers.registry import get_provider, list_providers
from alpha_agents.settings import ProviderName

__all__ = [
    "ChatResponse",
    "LLMProvider",
    "Message",
    "ModelTier",
    "ProviderName",
    "StreamEvent",
    "ToolCall",
    "ToolDefinition",
    "Usage",
    "get_provider",
    "list_providers",
]
