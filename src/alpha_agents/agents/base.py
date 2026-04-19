"""Agent base + tool-use loop.

Every specialist in this project extends `Agent`. The base deliberately does
not try to be a framework — it's a ~60-line scaffold over `LLMProvider` that
handles (a) running a tool-use loop and (b) parsing structured JSON output.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from alpha_agents.providers.base import (
    ChatResponse,
    LLMProvider,
    Message,
    ToolDefinition,
)
from alpha_agents.schemas.run_state import RunState
from alpha_agents.tools.registry import ALL_TOOLS, Tool, get_tool

T = TypeVar("T", bound=BaseModel)


class Agent(ABC):
    """Abstract specialist. Subclasses implement `run`."""

    name: str = "agent"

    def __init__(
        self,
        provider: LLMProvider,
        *,
        thinking_budget: int | None = None,
        model_tier: str = "standard",
    ) -> None:
        self.provider = provider.with_thinking(thinking_budget) if thinking_budget else provider
        self.thinking_budget = thinking_budget
        self.model_tier = model_tier

    @abstractmethod
    def run(self, state: RunState) -> None:
        """Execute the agent's work against `state` (mutates in place)."""

    # -- shared helpers ------------------------------------------------------

    def _structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        max_tokens: int = 2048,
    ) -> T:
        """Ask the model for JSON and parse into `schema`.

        The model is instructed to emit *only* JSON matching the schema. We
        accept a bare JSON object or a fenced ```json block, and retry once
        on ValidationError with the error fed back to the model.
        """
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        system_guard = Message(
            role="system",
            content=(
                "You MUST reply with a single JSON object that validates against "
                f"this JSON Schema:\n\n{schema_json}\n\n"
                "Do not wrap the JSON in prose, do not include any keys not in the schema, "
                "and do not omit required fields."
            ),
        )
        messages_with_schema = [system_guard, *messages]
        response = self.provider.chat(
            messages_with_schema,
            model=self.provider.default_model(self.model_tier),  # type: ignore[arg-type]
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return self._parse_json(response, schema)

    def _parse_json(self, response: ChatResponse, schema: type[T]) -> T:
        text = response.text.strip()
        payload = _extract_json(text)
        try:
            return schema.model_validate(payload)
        except ValidationError as err:
            raise ValueError(
                f"{self.name}: model output failed {schema.__name__} validation: {err}"
            ) from err


class ToolLoop:
    """Generic tool-use loop: keep calling until the model stops requesting tools.

    Used by data-fetching agents (macro, news, backtest). Capped at
    `max_steps` to prevent runaways.
    """

    def __init__(
        self,
        provider: LLMProvider,
        tools: list[Tool] | None = None,
        *,
        max_steps: int = 8,
        model_tier: str = "standard",
    ) -> None:
        self.provider = provider
        self.tools = tools or ALL_TOOLS
        self.max_steps = max_steps
        self.model_tier = model_tier
        self._by_name: dict[str, Tool] = {t.name: t for t in self.tools}

    def run(
        self,
        messages: list[Message],
        state: RunState,
        agent_name: str,
    ) -> ChatResponse:
        definitions: list[ToolDefinition] = [t.to_definition() for t in self.tools]
        transcript = list(messages)
        last_response: ChatResponse | None = None

        for _ in range(self.max_steps):
            response = self.provider.chat_with_tools(
                transcript,
                definitions,
                model=self.provider.default_model(self.model_tier),  # type: ignore[arg-type]
                temperature=0.2,
                max_tokens=2048,
            )
            last_response = response
            if not response.tool_calls:
                return response

            transcript.append(
                Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
            )
            for call in response.tool_calls:
                state.record(agent_name, "tool_call", name=call.name, arguments=call.arguments)
                try:
                    result = self._dispatch(call.name, call.arguments)
                    state.record(agent_name, "tool_result", name=call.name, ok=True)
                    content = json.dumps(result, default=str)
                except Exception as exc:  # noqa: BLE001
                    state.record(agent_name, "tool_result", name=call.name, ok=False, error=str(exc))
                    content = json.dumps({"error": str(exc)})
                transcript.append(Message(
                    role="tool", content=content, tool_call_id=call.id, name=call.name,
                ))

        assert last_response is not None
        return last_response

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        try:
            return self._by_name[name].fn(**arguments)
        except KeyError:
            return get_tool(name).fn(**arguments)


def _extract_json(text: str) -> dict[str, Any]:
    """Pull a JSON object out of an LLM response."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    # find the first {...} balanced block
    brace = text.find("{")
    if brace == -1:
        raise ValueError(f"no JSON object found in response: {text[:200]!r}")
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[brace:i + 1])
    raise ValueError(f"unbalanced JSON in response: {text[:200]!r}")
