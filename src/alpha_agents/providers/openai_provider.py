"""OpenAI adapter.

Uses the `openai` Python SDK. Reasoning mode switches to an o-series model and
passes `reasoning_effort`. For MCP-based tool use the agents in later layers
can reach for the Responses API + Agents SDK; this adapter stays at the
chat.completions surface for provider parity with Anthropic/Google.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Literal

from openai import OpenAI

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

# Approximate USD / 1M tokens. Pricing evolves — override via `estimate_cost_usd`.
_PRICES: dict[str, tuple[float, float]] = {
    "gpt-5": (2.50, 10.00),
    "gpt-5-mini": (0.15, 0.60),
    "o4-mini": (1.10, 4.40),
    "o5": (15.00, 60.00),
}

_MODELS: dict[ModelTier, str] = {
    "fast": "gpt-5-mini",
    "standard": "gpt-5",
    "reasoning": "o4-mini",
}


class OpenAIProvider:
    """`LLMProvider` implementation backed by the OpenAI chat.completions API."""

    name: str = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        thinking_budget: int | None = None,
    ) -> None:
        self._client = OpenAI(api_key=api_key or settings.openai_api_key)
        self.thinking_budget = thinking_budget

    # -- public interface ----------------------------------------------------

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
        params["stream"] = True

        with self._client.chat.completions.stream(**params) as stream:
            for event in stream:
                # openai-python streams events with a `type` attribute
                if event.type == "content.delta":
                    yield StreamEvent(kind="text", text=event.delta or "")
            final = stream.get_final_completion()

        usage = self._extract_usage(final)
        for call in final.choices[0].message.tool_calls or []:
            yield StreamEvent(
                kind="tool_call",
                tool_call=ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=json.loads(call.function.arguments or "{}"),
                ),
            )
        yield StreamEvent(kind="done", usage=usage)

    def with_thinking(self, budget_tokens: int) -> OpenAIProvider:
        return OpenAIProvider(
            api_key=self._client.api_key,
            thinking_budget=budget_tokens,
        )

    def estimate_cost_usd(self, usage: Usage, model: str) -> float:
        if model not in _PRICES:
            return 0.0
        in_price, out_price = _PRICES[model]
        in_tokens = usage.input_tokens - (usage.cached_input_tokens or 0)
        cached = (usage.cached_input_tokens or 0) * in_price * 0.5  # cached ~50%
        thinking = (usage.thinking_tokens or 0) * out_price
        return (
            in_tokens * in_price
            + usage.output_tokens * out_price
            + cached
            + thinking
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
        params: dict[str, Any] = {
            "model": model,
            "messages": [self._to_openai_message(m) for m in messages],
        }
        if model.startswith(("o", "gpt-5")) and self.thinking_budget is not None:
            params["reasoning_effort"] = self._effort_from_budget(self.thinking_budget)
            params["max_completion_tokens"] = max_tokens
        else:
            params["temperature"] = temperature
            params["max_tokens"] = max_tokens

        if tools:
            params["tools"] = [self._to_openai_tool(t) for t in tools]
            params["tool_choice"] = tool_choice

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
        response = self._client.chat.completions.create(**params)
        message = response.choices[0].message
        calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments or "{}"),
            )
            for tc in (message.tool_calls or [])
        ]
        return ChatResponse(
            text=message.content or "",
            tool_calls=calls,
            usage=self._extract_usage(response),
            model=chosen,
            finish_reason=response.choices[0].finish_reason or "stop",
            raw=response,
        )

    @staticmethod
    def _to_openai_message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "content": m.content, "tool_call_id": m.tool_call_id}
        if m.role == "assistant" and m.tool_calls:
            return {
                "role": "assistant",
                "content": m.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in m.tool_calls
                ],
            }
        return {"role": m.role, "content": m.content}

    @staticmethod
    def _to_openai_tool(t: ToolDefinition) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }

    @staticmethod
    def _extract_usage(response: Any) -> Usage:
        u = getattr(response, "usage", None)
        if u is None:
            return Usage()
        return Usage(
            input_tokens=getattr(u, "prompt_tokens", 0) or 0,
            output_tokens=getattr(u, "completion_tokens", 0) or 0,
            thinking_tokens=getattr(getattr(u, "completion_tokens_details", None),
                                    "reasoning_tokens", None),
            cached_input_tokens=getattr(getattr(u, "prompt_tokens_details", None),
                                        "cached_tokens", None),
        )

    @staticmethod
    def _effort_from_budget(budget: int) -> str:
        # OpenAI exposes reasoning as a coarse knob (low/medium/high) rather than a token budget.
        if budget <= 2048:
            return "low"
        if budget <= 8192:
            return "medium"
        return "high"
