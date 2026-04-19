"""Anthropic adapter.

Uses the `anthropic` Python SDK. Extended-thinking mode passes the `thinking`
parameter with a token budget; the provider surfaces the reasoning trace in
`ChatResponse.thinking`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

from anthropic import Anthropic

from alpha_agents.providers.base import (
    ChatResponse,
    Message,
    ModelTier,
    StreamEvent,
    ToolCall,
    ToolDefinition,
    Usage,
)
from alpha_agents.settings import settings

_PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-7": (15.00, 75.00),
}

_MODELS: dict[ModelTier, str] = {
    "fast": "claude-haiku-4-5-20251001",
    "standard": "claude-sonnet-4-6",
    "reasoning": "claude-opus-4-7",
}


class AnthropicProvider:
    """`LLMProvider` implementation backed by the Anthropic Messages API."""

    name: str = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        thinking_budget: int | None = None,
    ) -> None:
        self._client = Anthropic(api_key=api_key or settings.anthropic_api_key)
        self.thinking_budget = thinking_budget

    def default_model(self, tier: ModelTier = "standard") -> str:
        return _MODELS[tier]

    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        return self._invoke(
            messages, tools=None, model=model,
            temperature=temperature, max_tokens=max_tokens, tool_choice="auto",
        )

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
        return self._invoke(
            messages, tools=tools, model=model,
            temperature=temperature, max_tokens=max_tokens, tool_choice=tool_choice,
        )

    def stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        chosen = model or self._resolve_model("standard")
        params = self._build_request(messages, tools, chosen, temperature, max_tokens, "auto")

        with self._client.messages.stream(**params) as stream:
            for event in stream:
                if event.type == "content_block_delta":
                    delta = event.delta
                    if getattr(delta, "type", None) == "text_delta":
                        yield StreamEvent(kind="text", text=delta.text)
                    elif getattr(delta, "type", None) == "thinking_delta":
                        yield StreamEvent(kind="thinking", text=delta.thinking)
            final = stream.get_final_message()

        for block in final.content:
            if block.type == "tool_use":
                yield StreamEvent(
                    kind="tool_call",
                    tool_call=ToolCall(id=block.id, name=block.name, arguments=dict(block.input)),
                )
        yield StreamEvent(kind="done", usage=self._extract_usage(final))

    def with_thinking(self, budget_tokens: int) -> AnthropicProvider:
        return AnthropicProvider(
            api_key=self._client.api_key,
            thinking_budget=budget_tokens,
        )

    def estimate_cost_usd(self, usage: Usage, model: str) -> float:
        if model not in _PRICES:
            return 0.0
        in_price, out_price = _PRICES[model]
        in_tokens = usage.input_tokens - (usage.cached_input_tokens or 0)
        cached = (usage.cached_input_tokens or 0) * in_price * 0.1  # cache read ~10%
        return (
            in_tokens * in_price
            + usage.output_tokens * out_price
            + cached
        ) / 1_000_000

    # -- internals -----------------------------------------------------------

    def _resolve_model(self, tier: ModelTier) -> str:
        if self.thinking_budget is not None:
            return _MODELS["reasoning"]
        return _MODELS[tier]

    def _build_request(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None,
        model: str,
        temperature: float,
        max_tokens: int,
        tool_choice: Literal["auto", "required", "none"],
    ) -> dict[str, Any]:
        system_blocks = [m.content for m in messages if m.role == "system"]
        convo = [self._to_anthropic_message(m) for m in messages if m.role != "system"]

        params: dict[str, Any] = {
            "model": model,
            "messages": convo,
            "max_tokens": max_tokens,
        }
        if system_blocks:
            params["system"] = "\n\n".join(system_blocks)
        if tools:
            params["tools"] = [self._to_anthropic_tool(t) for t in tools]
            if tool_choice != "auto":
                params["tool_choice"] = {"type": "any" if tool_choice == "required" else "none"}

        if self.thinking_budget is not None:
            params["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
            # Temperature is fixed at 1.0 when thinking is enabled.
        else:
            params["temperature"] = temperature

        return params

    def _invoke(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None,
        model: str | None,
        temperature: float,
        max_tokens: int,
        tool_choice: Literal["auto", "required", "none"],
    ) -> ChatResponse:
        chosen = model or self._resolve_model("standard")
        params = self._build_request(messages, tools, chosen, temperature, max_tokens, tool_choice)
        response = self._client.messages.create(**params)

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(block.thinking)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))

        return ChatResponse(
            text="".join(text_parts),
            tool_calls=calls,
            usage=self._extract_usage(response),
            thinking="".join(thinking_parts) if thinking_parts else None,
            model=chosen,
            finish_reason=response.stop_reason or "stop",
            raw=response,
        )

    @staticmethod
    def _to_anthropic_message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                }],
            }
        if m.role == "assistant" and m.tool_calls:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            return {"role": "assistant", "content": blocks}
        return {"role": m.role, "content": m.content}

    @staticmethod
    def _to_anthropic_tool(t: ToolDefinition) -> dict[str, Any]:
        return {"name": t.name, "description": t.description, "input_schema": t.parameters}

    @staticmethod
    def _extract_usage(response: Any) -> Usage:
        u = getattr(response, "usage", None)
        if u is None:
            return Usage()
        return Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cached_input_tokens=getattr(u, "cache_read_input_tokens", None),
        )
