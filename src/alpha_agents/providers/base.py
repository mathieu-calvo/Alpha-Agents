"""Shared types + `LLMProvider` Protocol.

Every concrete provider (OpenAI, Anthropic, Google) implements this Protocol.
Agents depend only on the Protocol — they never import a specific SDK.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

# --- shared vocabulary ------------------------------------------------------

Role = Literal["system", "user", "assistant", "tool"]
ModelTier = Literal["fast", "standard", "reasoning"]


@dataclass
class ToolCall:
    """A request from the model to invoke a tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolDefinition:
    """A tool the model can call. `parameters` must be a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class Message:
    """One entry in a chat transcript.

    - `role="system"`: instructions
    - `role="user"`: human / upstream input
    - `role="assistant"`: model output (may include `tool_calls`)
    - `role="tool"`: a tool result; `tool_call_id` links back to the request
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class Usage:
    """Token accounting for a single call."""

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int | None = None
    cached_input_tokens: int | None = None


@dataclass
class ChatResponse:
    """Provider-agnostic result of a chat call."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    thinking: str | None = None
    model: str = ""
    finish_reason: str = "stop"
    raw: Any = None  # the provider's native response object, for debugging


@dataclass
class StreamEvent:
    """One chunk emitted by `stream()`.

    - `kind="text"`: partial assistant text
    - `kind="thinking"`: partial reasoning trace
    - `kind="tool_call"`: a completed tool-call specification
    - `kind="done"`: end of response; `usage` is populated
    """

    kind: Literal["text", "thinking", "tool_call", "done"]
    text: str = ""
    tool_call: ToolCall | None = None
    usage: Usage | None = None


# --- the Protocol agents depend on -----------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    """Unified chat / tool-use interface across OpenAI, Anthropic, Google."""

    name: str
    thinking_budget: int | None

    def default_model(self, tier: ModelTier = "standard") -> str:
        """Return the provider's recommended model for the given capability tier."""
        ...

    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        """Plain text-in / text-out call."""
        ...

    def chat_with_tools(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        model: str | None = None,
        tool_choice: Literal["auto", "required", "none"] = "auto",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        """Call that permits / requires the model to emit tool calls."""
        ...

    def stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        """Streaming version of `chat` / `chat_with_tools`."""
        ...

    def with_thinking(self, budget_tokens: int) -> LLMProvider:
        """Return a new provider instance configured for extended-thinking mode.

        `budget_tokens` is the per-call reasoning budget. Providers that do not
        support reasoning should raise `NotImplementedError`.
        """
        ...

    def estimate_cost_usd(self, usage: Usage, model: str) -> float:
        """Rough USD cost estimate given token counts and a model id."""
        ...
