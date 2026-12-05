"""Pure-stdlib Pluggable Live Provider Adapters (OpenAI, Anthropic, Local vLLM/Ollama).

Parses real API usage, prompt-cache counters, HTTP headers, and exact UTF-8
request/response payload bytes directly into HarnessTaxTracer-compatible
CallAccountingRecord dictionaries without requiring any third-party packages
or live API keys during offline testing.
"""

from __future__ import annotations

import abc
import json
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .models import LLMResponse, Message, TokenUsage, ToolCall, ToolSpec
from .prompting import estimate_tokens

ProviderKind = Literal["openai", "anthropic", "local_vllm", "local_ollama", "local"]


def _non_negative_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(0, parsed)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class HTTPTransportResponse:
    """Structured HTTP response capturing status, lowercased headers, body, and byte sizes."""

    status_code: int
    headers: dict[str, str]
    body: dict[str, Any]
    request_payload_bytes: int
    response_payload_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "headers": dict(self.headers),
            "body": self.body,
            "request_payload_bytes": self.request_payload_bytes,
            "response_payload_bytes": self.response_payload_bytes,
        }


LiveTransportFn = Callable[
    [str, dict[str, str], dict[str, Any]],
    HTTPTransportResponse,
]


def default_live_http_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout: float = 60.0,
) -> HTTPTransportResponse:
    """Pure-stdlib urllib HTTP POST transport returning status, headers, body, and byte lengths."""
    req_bytes = _canonical_json_bytes(payload)
    req = urllib.request.Request(url, data=req_bytes, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
            status_code = int(getattr(resp, "status", 200) or 200)
            resp_headers = {str(k).lower(): str(v) for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        raw_bytes = exc.read() if hasattr(exc, "read") else b""
        status_code = int(getattr(exc, "code", 500) or 500)
        resp_headers = (
            {str(k).lower(): str(v) for k, v in exc.headers.items()}
            if exc.headers is not None
            else {}
        )
        try:
            err_body = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {"error": str(exc)}
        except json.JSONDecodeError:
            err_body = {"error": raw_bytes.decode("utf-8", errors="replace") or str(exc)}
        return HTTPTransportResponse(
            status_code=status_code,
            headers=resp_headers,
            body=err_body if isinstance(err_body, dict) else {"error": err_body},
            request_payload_bytes=len(req_bytes),
            response_payload_bytes=len(raw_bytes),
        )

    decoded = raw_bytes.decode("utf-8") if raw_bytes else "{}"
    body = json.loads(decoded)
    if not isinstance(body, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(body).__name__}")
    return HTTPTransportResponse(
        status_code=status_code,
        headers=resp_headers,
        body=body,
        request_payload_bytes=len(req_bytes),
        response_payload_bytes=len(raw_bytes),
    )


class OfflineMockTransport:
    """Deterministic offline HTTP transport for testing without network access.

    Accepts either a pre-populated sequence of responses (dicts or
    HTTPTransportResponse objects) or a callable handler(url, headers, payload).
    """

    def __init__(
        self,
        responses: Sequence[HTTPTransportResponse | dict[str, Any]] | None = None,
        *,
        handler: Callable[[str, dict[str, str], dict[str, Any]], HTTPTransportResponse | dict[str, Any]] | None = None,
        default_headers: Mapping[str, str] | None = None,
        default_status: int = 200,
    ) -> None:
        self._queue: deque[HTTPTransportResponse | dict[str, Any]] = deque(responses or ())
        self._handler = handler
        self._default_headers = {str(k).lower(): str(v) for k, v in (default_headers or {}).items()}
        self._default_status = int(default_status)
        self.captured_requests: list[dict[str, Any]] = []

    def enqueue(self, response: HTTPTransportResponse | dict[str, Any]) -> None:
        self._queue.append(response)

    def __call__(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> HTTPTransportResponse:
        req_bytes = _canonical_json_bytes(payload)
        self.captured_requests.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": payload,
                "request_payload_bytes": len(req_bytes),
            }
        )

        if self._handler is not None:
            raw_resp = self._handler(url, headers, payload)
        elif self._queue:
            raw_resp = self._queue.popleft()
        else:
            raise IndexError("OfflineMockTransport exhausted: no queued responses left")

        if isinstance(raw_resp, HTTPTransportResponse):
            if raw_resp.request_payload_bytes > 0:
                return raw_resp
            return HTTPTransportResponse(
                status_code=raw_resp.status_code,
                headers=dict(raw_resp.headers),
                body=raw_resp.body,
                request_payload_bytes=len(req_bytes),
                response_payload_bytes=raw_resp.response_payload_bytes
                or len(_canonical_json_bytes(raw_resp.body)),
            )

        body = dict(raw_resp)
        resp_bytes = _canonical_json_bytes(body)
        resp_headers = dict(self._default_headers)
        resp_headers.setdefault("content-type", "application/json")
        resp_headers.setdefault("content-length", str(len(resp_bytes)))
        return HTTPTransportResponse(
            status_code=self._default_status,
            headers=resp_headers,
            body=body,
            request_payload_bytes=len(req_bytes),
            response_payload_bytes=len(resp_bytes),
        )


@dataclass(frozen=True, slots=True)
class ProviderUsageEnvelope:
    """Normalized per-call usage, KV-cache, header, and payload-byte telemetry."""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    payload_bytes: int
    response_payload_bytes: int
    headers: dict[str, str] = field(default_factory=dict)
    turn_index: int = 0

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("input_tokens and output_tokens must be >= 0")
        if self.cache_read_tokens < 0 or self.cache_write_tokens < 0:
            raise ValueError("cache_read_tokens and cache_write_tokens must be >= 0")
        if self.cache_read_tokens + self.cache_write_tokens > self.input_tokens:
            raise ValueError(
                "cache_read_tokens + cache_write_tokens cannot exceed input_tokens "
                f"({self.cache_read_tokens} + {self.cache_write_tokens} > {self.input_tokens})"
            )
        if self.payload_bytes < 0 or self.response_payload_bytes < 0:
            raise ValueError("payload_bytes and response_payload_bytes must be >= 0")

    @property
    def uncached_input_tokens(self) -> int:
        return self.input_tokens - self.cache_read_tokens - self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_token_usage(self) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.input_tokens,
            completion_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            payload_bytes=self.payload_bytes,
        )

    def to_harness_tax_record(
        self,
        *,
        prefix_tokens: int | None = None,
        unused_tool_schema_tokens: int = 0,
        subagent_calls: int = 0,
    ) -> dict[str, int]:
        """Emit the exact 9-key dict accepted by HarnessTaxTracer.from_telemetry(...).

        Enforces both CallAccountingRecord invariants:
        - unused_tool_schema_tokens <= prefix_tokens
        - cache_read_tokens + cache_write_tokens <= prefix_tokens + accumulated_context_tokens
        """
        total_in = max(0, int(self.input_tokens))
        if prefix_tokens is None:
            resolved_prefix = min(total_in, max(self.cache_read_tokens, self.cache_write_tokens))
        else:
            resolved_prefix = min(total_in, max(0, int(prefix_tokens)))
        accumulated_context = max(0, total_in - resolved_prefix)
        clamped_unused = min(resolved_prefix, max(0, int(unused_tool_schema_tokens)))
        clamped_cache_read = min(total_in, max(0, int(self.cache_read_tokens)))
        clamped_cache_write = min(
            max(0, total_in - clamped_cache_read),
            max(0, int(self.cache_write_tokens)),
        )
        return {
            "turn_index": max(0, int(self.turn_index)),
            "prefix_tokens": resolved_prefix,
            "unused_tool_schema_tokens": clamped_unused,
            "accumulated_context_tokens": accumulated_context,
            "new_output_tokens": max(0, int(self.output_tokens)),
            "subagent_calls": max(0, int(subagent_calls)),
            "cache_read_tokens": clamped_cache_read,
            "cache_write_tokens": clamped_cache_write,
            "payload_bytes": max(0, int(self.payload_bytes)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "turn_index": self.turn_index,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_tokens": self.total_tokens,
            "payload_bytes": self.payload_bytes,
            "response_payload_bytes": self.response_payload_bytes,
            "headers": dict(self.headers),
        }


class LiveProviderAdapter(abc.ABC):
    """Base pluggable HTTP/JSON provider adapter implementing the LLMProvider protocol."""

    provider_kind: str = "generic"

    def __init__(
        self,
        *,
        model: str,
        api_key: str = "",
        base_url: str,
        timeout: float = 60.0,
        transport: LiveTransportFn | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._transport: LiveTransportFn = transport or (
            lambda url, headers, payload: default_live_http_transport(
                url, headers, payload, timeout=self.timeout
            )
        )
        self.usage_envelopes: list[ProviderUsageEnvelope] = []
        self.harness_tax_records: list[dict[str, int]] = []
        self.last_interaction: dict[str, Any] | None = None

    @abc.abstractmethod
    def build_request(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Return (url, headers, json_payload)."""

    @abc.abstractmethod
    def parse_response(
        self,
        http_response: HTTPTransportResponse,
        *,
        turn_index: int,
    ) -> tuple[LLMResponse, ProviderUsageEnvelope]:
        """Parse HTTPTransportResponse into (LLMResponse, ProviderUsageEnvelope)."""

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        turn_index = len(self.usage_envelopes)
        url, headers, payload = self.build_request(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
        )
        http_response = self._transport(url, headers, payload)
        llm_response, envelope = self.parse_response(http_response, turn_index=turn_index)

        # Estimate prefix & unused tool schema tokens cleanly for HarnessTaxTracer
        used_tool_names = {tc.name for tc in llm_response.tool_calls}
        tool_schema_tokens = {
            spec.name: estimate_tokens(json.dumps(spec.to_schema_dict(), sort_keys=True))
            for spec in tools
        }
        est_prefix = estimate_tokens(system_prompt) + sum(tool_schema_tokens.values())
        unused_tools_tokens = sum(
            tok for name, tok in tool_schema_tokens.items() if name not in used_tool_names
        )
        subagent_calls = sum(1 for tc in llm_response.tool_calls if tc.name == "delegate_explore")
        tax_record = envelope.to_harness_tax_record(
            prefix_tokens=min(envelope.input_tokens, est_prefix),
            unused_tool_schema_tokens=unused_tools_tokens,
            subagent_calls=subagent_calls,
        )

        self.usage_envelopes.append(envelope)
        self.harness_tax_records.append(tax_record)
        self.last_interaction = {
            "turn_index": turn_index,
            "provider_kind": self.provider_kind,
            "model": self.model,
            "endpoint": url,
            "request_headers": dict(headers),
            "request_payload": payload,
            "response_status": http_response.status_code,
            "response_headers": dict(http_response.headers),
            "response_payload": http_response.body,
            "usage_envelope": envelope.to_dict(),
            "harness_tax_record": dict(tax_record),
        }
        return llm_response


class OpenAILiveAdapter(LiveProviderAdapter):
    """OpenAI Chat Completions live adapter parsing prompt_tokens_details.cached_tokens."""

    provider_kind: str = "openai"

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout: float = 60.0,
        transport: LiveTransportFn | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        )
        self.temperature = temperature

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        wire_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg.role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "name": msg.tool_name or "",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, sort_keys=True),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                wire_messages.append({"role": msg.role, "content": msg.content})

        wire_tools = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters or {"type": "object", "properties": {}},
                },
            }
            for spec in sorted(tools, key=lambda t: t.name)
        ]

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": wire_messages,
        }
        if wire_tools:
            payload["tools"] = wire_tools

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return f"{self.base_url}/chat/completions", headers, payload

    def parse_response(
        self,
        http_response: HTTPTransportResponse,
        *,
        turn_index: int,
    ) -> tuple[LLMResponse, ProviderUsageEnvelope]:
        data = http_response.body
        if http_response.status_code >= 400 or "error" in data:
            err = data.get("error", data)
            if isinstance(err, dict):
                raise ValueError(
                    f"OpenAI API error (status={http_response.status_code}): "
                    f"{err.get('message', err)}"
                )
            raise ValueError(f"OpenAI API error (status={http_response.status_code}): {err!r}")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI response missing non-empty 'choices' list")
        choice = choices[0]
        message = choice.get("message") or {}
        content = str(message.get("content") or "")

        tool_calls: list[ToolCall] = []
        for idx, raw_tc in enumerate(message.get("tool_calls") or []):
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            else:
                parsed_args = {}
            tool_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args,
                )
            )

        raw_usage = data.get("usage")
        raw_usage = raw_usage if isinstance(raw_usage, Mapping) else {}
        input_tokens = _non_negative_int(
            raw_usage.get("prompt_tokens", raw_usage.get("input_tokens", 0))
        )
        output_tokens = _non_negative_int(
            raw_usage.get("completion_tokens", raw_usage.get("output_tokens", 0))
        )
        details = raw_usage.get("prompt_tokens_details") or {}
        raw_cached = (
            details.get("cached_tokens")
            if isinstance(details, Mapping) and "cached_tokens" in details
            else raw_usage.get("cached_tokens", 0)
        )
        cache_read_tokens = min(input_tokens, _non_negative_int(raw_cached))
        cache_write_tokens = 0

        envelope = ProviderUsageEnvelope(
            provider=self.provider_kind,
            model=str(data.get("model") or self.model),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            payload_bytes=http_response.request_payload_bytes,
            response_payload_bytes=http_response.response_payload_bytes,
            headers=dict(http_response.headers),
            turn_index=turn_index,
        )
        llm_response = LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=envelope.to_token_usage(),
            raw=data,
        )
        return llm_response, envelope


class AnthropicLiveAdapter(LiveProviderAdapter):
    """Anthropic Messages API live adapter with exact prompt-cache token accounting.

    Anthropic's `usage.input_tokens` reports *uncached* input tokens separately from
    `cache_read_input_tokens` and `cache_creation_input_tokens`, so total input tokens
    equals `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`.
    """

    provider_kind: str = "anthropic"

    def __init__(
        self,
        *,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: str = "",
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        enable_prompt_cache: bool = True,
        anthropic_version: str = "2023-06-01",
        timeout: float = 60.0,
        transport: LiveTransportFn | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        )
        self.max_tokens = int(max_tokens)
        self.enable_prompt_cache = bool(enable_prompt_cache)
        self.anthropic_version = anthropic_version

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        wire_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                wire_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "",
                                "content": msg.content,
                            }
                        ],
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                wire_messages.append({"role": "assistant", "content": blocks})
            elif msg.role != "system":
                wire_messages.append({"role": msg.role, "content": msg.content})

        wire_tools = [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.parameters or {"type": "object", "properties": {}},
            }
            for spec in sorted(tools, key=lambda t: t.name)
        ]

        system_block: Any
        if self.enable_prompt_cache:
            system_block = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            system_block = system_prompt

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_block,
            "messages": wire_messages,
        }
        if wire_tools:
            payload["tools"] = wire_tools

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": self.anthropic_version,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return f"{self.base_url}/v1/messages", headers, payload

    def parse_response(
        self,
        http_response: HTTPTransportResponse,
        *,
        turn_index: int,
    ) -> tuple[LLMResponse, ProviderUsageEnvelope]:
        data = http_response.body
        if http_response.status_code >= 400 or data.get("type") == "error" or "error" in data:
            err = data.get("error", data)
            if isinstance(err, dict):
                raise ValueError(
                    f"Anthropic API error (status={http_response.status_code}, "
                    f"type={err.get('type', 'error')}): {err.get('message', err)}"
                )
            raise ValueError(f"Anthropic API error (status={http_response.status_code}): {err!r}")

        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ValueError("Anthropic response missing required 'content' list")

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, block in enumerate(blocks):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                raw_input = block.get("input")
                args = dict(raw_input) if isinstance(raw_input, dict) else {}
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{idx}"),
                        name=str(block.get("name") or ""),
                        arguments=args,
                    )
                )

        raw_usage = data.get("usage")
        raw_usage = raw_usage if isinstance(raw_usage, Mapping) else {}
        uncached_in = _non_negative_int(raw_usage.get("input_tokens", 0))
        cache_read = _non_negative_int(raw_usage.get("cache_read_input_tokens", 0))
        cache_write = _non_negative_int(raw_usage.get("cache_creation_input_tokens", 0))
        total_input_tokens = uncached_in + cache_read + cache_write
        output_tokens = _non_negative_int(raw_usage.get("output_tokens", 0))

        envelope = ProviderUsageEnvelope(
            provider=self.provider_kind,
            model=str(data.get("model") or self.model),
            input_tokens=total_input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            payload_bytes=http_response.request_payload_bytes,
            response_payload_bytes=http_response.response_payload_bytes,
            headers=dict(http_response.headers),
            turn_index=turn_index,
        )
        llm_response = LLMResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=tool_calls,
            finish_reason=str(data.get("stop_reason") or "end_turn"),
            usage=envelope.to_token_usage(),
            raw=data,
        )
        return llm_response, envelope


class LocalOpenAICompatibleAdapter(OpenAILiveAdapter):
    """OpenAI-compatible local endpoint adapter (vLLM / Ollama).

    Supports optional authentication (omits Authorization header when api_key is
    empty or "none") and handles vLLM/Ollama usage fallbacks (`cached_tokens`,
    `prompt_eval_count`, `eval_count`).
    """

    def __init__(
        self,
        *,
        model: str = "qwen2.5-coder:7b",
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key: str = "",
        backend: Literal["ollama", "vllm"] = "ollama",
        temperature: float = 0.0,
        timeout: float = 60.0,
        transport: LiveTransportFn | None = None,
    ) -> None:
        self.backend = backend
        self.provider_kind = f"local_{backend}"
        super().__init__(
            model=model,
            api_key="" if api_key.lower() == "none" else api_key,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
            transport=transport,
        )

    def parse_response(
        self,
        http_response: HTTPTransportResponse,
        *,
        turn_index: int,
    ) -> tuple[LLMResponse, ProviderUsageEnvelope]:
        data = http_response.body
        # Support Ollama native fallback fields if `usage` is absent, None, or empty
        if (not isinstance(data.get("usage"), Mapping) or not data.get("usage")) and (
            "prompt_eval_count" in data or "eval_count" in data
        ):
            patched = dict(data)
            patched["usage"] = {
                "prompt_tokens": _non_negative_int(data.get("prompt_eval_count", 0)),
                "completion_tokens": _non_negative_int(data.get("eval_count", 0)),
                "cached_tokens": _non_negative_int(data.get("cached_tokens", 0)),
            }
            http_response = HTTPTransportResponse(
                status_code=http_response.status_code,
                headers=dict(http_response.headers),
                body=patched,
                request_payload_bytes=http_response.request_payload_bytes,
                response_payload_bytes=http_response.response_payload_bytes,
            )
        return super().parse_response(http_response, turn_index=turn_index)


def create_live_provider(
    kind: ProviderKind,
    **kwargs: Any,
) -> LiveProviderAdapter:
    """Factory creating a pluggable live provider adapter by kind."""
    normalized = kind.strip().lower()
    if normalized == "openai":
        return OpenAILiveAdapter(**kwargs)
    if normalized == "anthropic":
        return AnthropicLiveAdapter(**kwargs)
    if normalized in ("local_ollama", "local"):
        kwargs.setdefault("backend", "ollama")
        return LocalOpenAICompatibleAdapter(**kwargs)
    if normalized == "local_vllm":
        kwargs.setdefault("backend", "vllm")
        kwargs.setdefault("base_url", "http://127.0.0.1:8000/v1")
        return LocalOpenAICompatibleAdapter(**kwargs)
    raise ValueError(
        f"Unsupported live provider kind {kind!r}; expected one of "
        "'openai', 'anthropic', 'local_ollama', 'local_vllm', 'local'"
    )
