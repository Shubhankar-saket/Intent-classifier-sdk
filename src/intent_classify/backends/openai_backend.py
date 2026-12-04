"""OpenAI-compatible adapter (OpenAI, Azure OpenAI, vLLM, Ollama, ... via ``base_url`` or ``client``)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from ..types import Usage
from .base import LLMError, LLMResponse


class OpenAIBackend:
    name = "openai"

    def __init__(
        self,
        model: str,
        client: Any = None,
        price_per_mtok: tuple[float, float] | None = None,
        reasoning_effort: str | None = None,  # reasoning models only, e.g. "low"
        async_client: Any = None,
        **client_kwargs: Any,
    ):
        import openai

        self.model = model
        self.price = price_per_mtok
        self.reasoning_effort = reasoning_effort
        self._openai = openai
        # timeout / max_retries / base_url / api_key ... reach both the sync and the async client.
        self.client = client or openai.OpenAI(**client_kwargs)
        self._client_kwargs = client_kwargs
        self._custom_client = client is not None
        self._async_client: Any = async_client

    def complete_json(self, system: str, user: str, schema: dict[str, Any], schema_name: str) -> LLMResponse:
        try:
            resp = self.client.chat.completions.create(**self._request(system, user, schema, schema_name))
        except (self._openai.APIStatusError, self._openai.APIConnectionError) as e:
            raise self._error(e) from e
        return self._parse(resp)

    async def acomplete_json(self, system: str, user: str, schema: dict[str, Any], schema_name: str) -> LLMResponse:
        if self._async_client is None:
            if self._custom_client:  # a caller's sync client can't be cloned: run it off the event loop
                return await asyncio.to_thread(self.complete_json, system, user, schema, schema_name)
            self._async_client = self._openai.AsyncOpenAI(**self._client_kwargs)
        try:
            resp = await self._async_client.chat.completions.create(**self._request(system, user, schema, schema_name))
        except (self._openai.APIStatusError, self._openai.APIConnectionError) as e:
            raise self._error(e) from e
        return self._parse(resp)

    def _request(self, system: str, user: str, schema: dict[str, Any], schema_name: str) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.reasoning_effort:
            extra["reasoning_effort"] = self.reasoning_effort
        return dict(
            **extra,
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        )

    def _error(self, e: Exception) -> LLMError:
        if isinstance(e, self._openai.APIStatusError):
            return LLMError(f"openai API error {e.status_code}: {e.message}")
        return LLMError(f"openai connection error: {e}")

    def _parse(self, resp: Any) -> LLMResponse:
        msg = resp.choices[0].message
        usage = Usage(llm_calls=1)
        if resp.usage:
            cached = getattr(getattr(resp.usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            usage.input_tokens = resp.usage.prompt_tokens - cached
            usage.cache_read_tokens = cached
            usage.output_tokens = resp.usage.completion_tokens
            if self.price:
                p_in, p_out = self.price
                usage.estimated_cost_usd = (
                    usage.input_tokens * p_in + cached * p_in * 0.5 + usage.output_tokens * p_out
                ) / 1e6
        if getattr(msg, "refusal", None):
            return LLMResponse(data=None, usage=usage, refusal="refusal")
        if not msg.content:
            raise LLMError(f"empty response (finish_reason={resp.choices[0].finish_reason})")
        return LLMResponse(data=json.loads(msg.content), usage=usage)
