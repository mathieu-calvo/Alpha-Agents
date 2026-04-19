"""Google Gemini adapter.

Uses the `google-genai` SDK (the unified 2024+ client, not the legacy
`google-generativeai`). Thinking mode is passed via `thinking_config`;
reasoning traces are surfaced through `include_thoughts=True`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

from google import genai
from google.genai import types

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
    "gemini-2.5-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 5.00),
    "gemini-3-pro": (5.00, 20.00),
}

_MODELS: dict[ModelTier, str] = {
    "fast": "gemini-2.5-flash",
    "standard": "gemini-2.5-pro",
    "reasoning": "gemini-3-pro",
}


class GoogleProvider:
    """`LLMProvider` implementation backed by the Google `genai` SDK."""

    name: str = "google"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        thinking_budget: int | None = None,
    ) -> None:
        self._api_key = api_key or settings.google_api_key
        self._client = genai.Client(api_key=self._api_key)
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
        contents, config = self._build_request(
            messages, tools, temperature, max_tokens, "auto"
        )
        final_response: Any = None
        for chunk in self._client.models.generate_content_stream(
            model=chosen, contents=contents, config=config,
        ):
            for candidate in chunk.candidates or []:
                for part in getattr(candidate.content, "parts", []) or []:
                    if getattr(part, "thought", False) and getattr(part, "text", None):
                        yield StreamEvent(kind="thinking", text=part.text)
                    elif getattr(part, "text", None):
                        yield StreamEvent(kind="text", text=part.text)
            final_response = chunk

        for call in self._extract_function_calls(final_response):
            yield StreamEvent(kind="tool_call", tool_call=call)
        yield StreamEvent(kind="done", usage=self._extract_usage(final_response))

    def with_thinking(self, budget_tokens: int) -> GoogleProvider:
        return GoogleProvider(api_key=self._api_key, thinking_budget=budget_tokens)

    def estimate_cost_usd(self, usage: Usage, model: str) -> float:
        if model not in _PRICES:
            return 0.0
        in_price, out_price = _PRICES[model]
        in_tokens = usage.input_tokens - (usage.cached_input_tokens or 0)
        cached = (usage.cached_input_tokens or 0) * in_price * 0.25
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
        temperature: float,
        max_tokens: int,
        tool_choice: Literal["auto", "required", "none"],
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        system_text = "\n\n".join(m.content for m in messages if m.role == "system") or None
        contents = [self._to_genai_content(m) for m in messages if m.role != "system"]

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_text:
            config_kwargs["system_instruction"] = system_text
        if tools:
            config_kwargs["tools"] = [
                types.Tool(function_declarations=[self._to_genai_tool(t) for t in tools])
            ]
            mode = {"auto": "AUTO", "required": "ANY", "none": "NONE"}[tool_choice]
            config_kwargs["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=mode)
            )
        if self.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget,
                include_thoughts=True,
            )
        return contents, types.GenerateContentConfig(**config_kwargs)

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
        contents, config = self._build_request(
            messages, tools, temperature, max_tokens, tool_choice
        )
        response = self._client.models.generate_content(
            model=chosen, contents=contents, config=config,
        )
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        for candidate in response.candidates or []:
            for part in getattr(candidate.content, "parts", []) or []:
                if getattr(part, "thought", False) and getattr(part, "text", None):
                    thinking_parts.append(part.text)
                elif getattr(part, "text", None):
                    text_parts.append(part.text)
        return ChatResponse(
            text="".join(text_parts),
            tool_calls=self._extract_function_calls(response),
            usage=self._extract_usage(response),
            thinking="".join(thinking_parts) if thinking_parts else None,
            model=chosen,
            finish_reason=self._extract_finish_reason(response),
            raw=response,
        )

    @staticmethod
    def _to_genai_content(m: Message) -> types.Content:
        if m.role == "tool":
            return types.Content(
                role="user",
                parts=[types.Part.from_function_response(
                    name=m.name or "tool",
                    response={"result": m.content},
                )],
            )
        if m.role == "assistant" and m.tool_calls:
            parts: list[types.Part] = []
            if m.content:
                parts.append(types.Part.from_text(text=m.content))
            for tc in m.tool_calls:
                parts.append(types.Part.from_function_call(name=tc.name, args=tc.arguments))
            return types.Content(role="model", parts=parts)
        role = "model" if m.role == "assistant" else "user"
        return types.Content(role=role, parts=[types.Part.from_text(text=m.content)])

    @staticmethod
    def _to_genai_tool(t: ToolDefinition) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=t.name,
            description=t.description,
            parameters=t.parameters,
        )

    @staticmethod
    def _extract_function_calls(response: Any) -> list[ToolCall]:
        calls: list[ToolCall] = []
        if response is None:
            return calls
        for idx, fc in enumerate(getattr(response, "function_calls", None) or []):
            calls.append(
                ToolCall(
                    id=getattr(fc, "id", None) or f"call_{idx}",
                    name=fc.name,
                    arguments=dict(fc.args or {}),
                )
            )
        return calls

    @staticmethod
    def _extract_usage(response: Any) -> Usage:
        if response is None:
            return Usage()
        u = getattr(response, "usage_metadata", None)
        if u is None:
            return Usage()
        return Usage(
            input_tokens=getattr(u, "prompt_token_count", 0) or 0,
            output_tokens=getattr(u, "candidates_token_count", 0) or 0,
            thinking_tokens=getattr(u, "thoughts_token_count", None),
            cached_input_tokens=getattr(u, "cached_content_token_count", None),
        )

    @staticmethod
    def _extract_finish_reason(response: Any) -> str:
        for candidate in getattr(response, "candidates", None) or []:
            reason = getattr(candidate, "finish_reason", None)
            if reason:
                return str(reason)
        return "stop"
