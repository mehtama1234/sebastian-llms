"""Pure-stdlib Deterministic VCR Cassette Recorder & Replayer with Fail-Closed Redaction.

Records full provider HTTP/LLM interactions (request headers, payload, response
status/headers/body, normalized usage, HarnessTaxTracer records, and LLMResponse)
into canonical `vcr.v1` JSON cassettes with automatic secret/API-key redaction,
and replays them deterministically offline with zero network calls.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .guardrails import REDACTED_SECRET_MARKER, redact_egress
from .live_providers import LiveProviderAdapter
from .models import LLMResponse, Message, TokenUsage, ToolCall, ToolSpec
from .prompting import estimate_tokens
from .providers import LLMProvider

VCR_SCHEMA_VERSION = "vcr.v1"

_SAFE_TELEMETRY_HEADER_PREFIXES: tuple[str, ...] = (
    "x-ratelimit-",
    "anthropic-ratelimit-",
    "openai-processing-",
    "x-request-id",
    "request-id",
    "content-type",
    "content-length",
    "anthropic-version",
)

_SENSITIVE_HEADER_EXACT: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "x-access-token",
        "cookie",
        "set-cookie",
        "x-openai-api-key",
        "x-anthropic-api-key",
    }
)

_SENSITIVE_HEADER_SUBSTRINGS: tuple[str, ...] = (
    "secret",
    "token",
    "key",
    "password",
    "passwd",
    "auth",
    "cookie",
    "credential",
)

_SENSITIVE_JSON_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "x-api-key",
        "access_token",
        "refresh_token",
        "auth_token",
        "id_token",
        "secret",
        "secret_key",
        "client_secret",
        "password",
        "passwd",
        "private_key",
        "authorization",
        "proxy-authorization",
    }
)

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "auth",
        "secret",
        "password",
        "sig",
        "signature",
    }
)

_ENV_SECRET_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "AWS_",
    "OPENAI_",
    "ANTHROPIC_",
    "GITHUB_",
    "GH_",
)

_UNREDACTED_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    ),
    re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\bBearer\s+(?!\[REDACTED:SECRET\])[A-Za-z0-9._\-]{8,}\b"),
)


class VCRRedactionError(ValueError):
    """Raised fail-closed when an unredacted secret is detected in a VCR cassette."""


class VCRCassetteError(ValueError):
    """Raised when a VCR cassette fails schema, integrity, or replay validation."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _is_sensitive_header(name: str) -> bool:
    low = name.strip().lower()
    if low in _SENSITIVE_HEADER_EXACT:
        return True
    if any(low.startswith(prefix) for prefix in _SAFE_TELEMETRY_HEADER_PREFIXES):
        return False
    return any(sub in low for sub in _SENSITIVE_HEADER_SUBSTRINGS)


def _is_sensitive_json_key(key: str) -> bool:
    low = key.strip().lower()
    if low in _SENSITIVE_JSON_KEYS:
        return True
    if low.endswith("_api_key") or low.endswith("_secret") or low.endswith("_password"):
        return True
    return False


class VCRRedactor:
    """Deterministic multi-layer secret redactor for VCR cassettes."""

    def __init__(
        self,
        *,
        extra_secrets: Sequence[str] = (),
        redact_env_secrets: bool = True,
    ) -> None:
        secrets: list[str] = []
        for item in extra_secrets:
            if isinstance(item, str) and len(item) >= 4 and item != REDACTED_SECRET_MARKER:
                secrets.append(item)
        if redact_env_secrets:
            for env_key, env_val in sorted(os.environ.items()):
                upper = env_key.upper()
                if (
                    any(sub in upper for sub in _ENV_SECRET_SUBSTRINGS)
                    and len(env_val) >= 8
                    and env_val != REDACTED_SECRET_MARKER
                ):
                    secrets.append(env_val)
        # Longest-first so substrings do not partially mask longer tokens.
        self._extra_secrets: tuple[str, ...] = tuple(
            sorted(set(secrets), key=len, reverse=True)
        )

    def redact_text(self, text: str) -> tuple[str, int]:
        if not text:
            return text, 0
        out, count = redact_egress(text)
        for secret in self._extra_secrets:
            if secret in out:
                occurrences = out.count(secret)
                out = out.replace(secret, REDACTED_SECRET_MARKER)
                count += occurrences
        return out, count

    def redact_url(self, url: str) -> tuple[str, int]:
        if not url:
            return url, 0
        parsed = urllib.parse.urlsplit(url)
        count = 0
        if parsed.query:
            pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            redacted_pairs: list[tuple[str, str]] = []
            for k, v in pairs:
                if _is_sensitive_query_key(k) and v != REDACTED_SECRET_MARKER:
                    redacted_pairs.append((k, REDACTED_SECRET_MARKER))
                    count += 1
                else:
                    rv, c = self.redact_text(v)
                    redacted_pairs.append((k, rv))
                    count += c
            new_query = urllib.parse.urlencode(redacted_pairs)
            url = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment)
            )
        redacted_url, text_count = self.redact_text(url)
        return redacted_url, count + text_count

    def redact_headers(self, headers: Mapping[str, Any]) -> tuple[dict[str, str], int]:
        redacted: dict[str, str] = {}
        count = 0
        for raw_k, raw_v in sorted(headers.items(), key=lambda kv: str(kv[0]).lower()):
            key = str(raw_k).lower()
            val = str(raw_v)
            if _is_sensitive_header(key):
                if val and val != REDACTED_SECRET_MARKER:
                    redacted[key] = REDACTED_SECRET_MARKER
                    count += 1
                else:
                    redacted[key] = REDACTED_SECRET_MARKER if val else ""
            else:
                rv, c = self.redact_text(val)
                redacted[key] = rv
                count += c
        return redacted, count

    def redact_value(self, value: Any) -> tuple[Any, int]:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            total = 0
            for raw_k, raw_v in value.items():
                k = str(raw_k)
                if _is_sensitive_json_key(k):
                    if isinstance(raw_v, str) and raw_v and raw_v != REDACTED_SECRET_MARKER:
                        out[k] = REDACTED_SECRET_MARKER
                        total += 1
                    elif isinstance(raw_v, str):
                        out[k] = raw_v
                    else:
                        out[k] = REDACTED_SECRET_MARKER
                        total += 1
                else:
                    rv, c = self.redact_value(raw_v)
                    out[k] = rv
                    total += c
            return out, total
        if isinstance(value, list):
            items: list[Any] = []
            total = 0
            for item in value:
                rv, c = self.redact_value(item)
                items.append(rv)
                total += c
            return items, total
        if isinstance(value, tuple):
            items_t: list[Any] = []
            total = 0
            for item in value:
                rv, c = self.redact_value(item)
                items_t.append(rv)
                total += c
            return items_t, total
        return value, 0


_SENSITIVE_QUERY_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_secret",
    "_token",
    "_password",
)

_BASE64_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_-])"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b[A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD|SECRET|TOKEN)\s*[=:]\s*['\"]?[^\s'\",;&]{8,}"
)


def _is_sensitive_query_key(key: str) -> bool:
    low = key.strip().lower()
    if low in _SENSITIVE_QUERY_KEYS:
        return True
    return any(low.endswith(suffix) for suffix in _SENSITIVE_QUERY_SUFFIXES)


def _contains_base64_secret(text: str) -> bool:
    for match in _BASE64_TOKEN_RE.finditer(text):
        token = match.group(0)
        if len(token) > 4096:
            continue
        padded = token + ("=" * ((4 - len(token) % 4) % 4))
        for decoder in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                raw = decoder(padded.encode("ascii"))
                decoded = raw.decode("utf-8")
            except Exception:
                continue
            if decoded and all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
                if any(pat.search(decoded) for pat in _UNREDACTED_SECRET_PATTERNS) or _KV_SECRET_RE.search(decoded):
                    return True
                break
    return False


def _assert_no_unredacted_query_secrets(url: str, path: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if not parsed.query:
        return
    for qk, qv in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        if (
            _is_sensitive_query_key(qk)
            and qv
            and qv != REDACTED_SECRET_MARKER
        ):
            raise VCRRedactionError(
                f"Unredacted sensitive query parameter {qk!r} at {path}"
            )


def assert_no_unredacted_secrets(payload: Any, *, _path: str = "$") -> None:
    """Fail-closed recursive scanner raising VCRRedactionError if any secret remains."""
    if isinstance(payload, str):
        for pat in _UNREDACTED_SECRET_PATTERNS:
            if pat.search(payload):
                raise VCRRedactionError(
                    f"Unredacted secret pattern detected at {_path}"
                )
        if _contains_base64_secret(payload):
            raise VCRRedactionError(
                f"Unredacted base64-encoded secret detected at {_path}"
            )
        if "?" in payload and "://" in payload:
            _assert_no_unredacted_query_secrets(payload, _path)
        return
    if isinstance(payload, Mapping):
        for raw_k, raw_v in payload.items():
            k = str(raw_k)
            child_path = f"{_path}.{k}"
            low = k.lower()
            if low in ("request_headers", "response_headers", "headers") and isinstance(
                raw_v, Mapping
            ):
                for hk, hv in raw_v.items():
                    hkey = str(hk).lower()
                    hval = str(hv)
                    if _is_sensitive_header(hkey) and hval and hval != REDACTED_SECRET_MARKER:
                        raise VCRRedactionError(
                            f"Unredacted sensitive header {hkey!r} at {child_path}.{hkey}"
                        )
                    assert_no_unredacted_secrets(hval, _path=f"{child_path}.{hkey}")
                continue
            if low == "endpoint" and isinstance(raw_v, str) and "?" in raw_v:
                _assert_no_unredacted_query_secrets(raw_v, child_path)
            if _is_sensitive_json_key(k) and isinstance(raw_v, str) and raw_v:
                if raw_v != REDACTED_SECRET_MARKER:
                    raise VCRRedactionError(
                        f"Unredacted sensitive key {k!r} at {child_path}"
                    )
            assert_no_unredacted_secrets(raw_v, _path=child_path)
        return
    if isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_no_unredacted_secrets(item, _path=f"{_path}[{idx}]")


def _serialize_llm_response(response: LLMResponse) -> dict[str, Any]:
    return {
        "content": response.content,
        "tool_calls": [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
                "kind": tc.kind,
                "target": tc.target,
            }
            for tc in response.tool_calls
        ],
        "finish_reason": response.finish_reason,
        "usage": response.usage.to_dict(),
    }


def _deserialize_llm_response(data: Mapping[str, Any]) -> LLMResponse:
    raw_usage = data.get("usage") or {}
    usage = TokenUsage(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
        completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        cache_read_tokens=int(raw_usage.get("cache_read_tokens", 0)),
        cache_write_tokens=int(raw_usage.get("cache_write_tokens", 0)),
        payload_bytes=int(raw_usage.get("payload_bytes", 0)),
    )
    tool_calls = [
        ToolCall(
            id=str(tc.get("id", "")),
            name=str(tc.get("name", "")),
            arguments=dict(tc.get("arguments") or {}),
            kind=str(tc.get("kind", "")),
            target=str(tc.get("target", "")),
        )
        for tc in (data.get("tool_calls") or [])
    ]
    return LLMResponse(
        content=str(data.get("content", "")),
        tool_calls=tool_calls,
        finish_reason=str(data.get("finish_reason", "stop")),
        usage=usage,
        raw=None,
    )


def _compute_call_request_sha256(
    *,
    system_prompt: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
) -> str:
    canonical = {
        "system_prompt": system_prompt,
        "messages": [m.to_dict() for m in messages],
        "tools": [t.to_schema_dict() for t in sorted(tools, key=lambda spec: spec.name)],
    }
    return _sha256_canonical(canonical)


@dataclass(frozen=True, slots=True)
class VCREntry:
    """Single recorded and redacted LLM/HTTP turn interaction."""

    turn_index: int
    provider_kind: str
    model: str
    endpoint: str
    request_sha256: str
    request_headers: dict[str, str]
    request_payload: dict[str, Any]
    response_status: int
    response_headers: dict[str, str]
    response_payload: dict[str, Any]
    usage: dict[str, int]
    harness_tax_record: dict[str, int]
    llm_response: dict[str, Any]
    redactions_applied: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "provider_kind": self.provider_kind,
            "model": self.model,
            "endpoint": self.endpoint,
            "request_sha256": self.request_sha256,
            "request_headers": dict(self.request_headers),
            "request_payload": self.request_payload,
            "response_status": self.response_status,
            "response_headers": dict(self.response_headers),
            "response_payload": self.response_payload,
            "usage": dict(self.usage),
            "harness_tax_record": dict(self.harness_tax_record),
            "llm_response": self.llm_response,
            "redactions_applied": self.redactions_applied,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VCREntry:
        return cls(
            turn_index=int(data["turn_index"]),
            provider_kind=str(data["provider_kind"]),
            model=str(data["model"]),
            endpoint=str(data["endpoint"]),
            request_sha256=str(data["request_sha256"]),
            request_headers={str(k): str(v) for k, v in (data.get("request_headers") or {}).items()},
            request_payload=dict(data.get("request_payload") or {}),
            response_status=int(data.get("response_status", 200)),
            response_headers={
                str(k): str(v) for k, v in (data.get("response_headers") or {}).items()
            },
            response_payload=dict(data.get("response_payload") or {}),
            usage={str(k): int(v) for k, v in (data.get("usage") or {}).items()},
            harness_tax_record={
                str(k): int(v) for k, v in (data.get("harness_tax_record") or {}).items()
            },
            llm_response=dict(data.get("llm_response") or {}),
            redactions_applied=int(data.get("redactions_applied", 0)),
        )


@dataclass(frozen=True, slots=True)
class VCRCassette:
    """Canonical `vcr.v1` recorded trajectory cassette with SHA-256 integrity."""

    cassette_id: str
    task_id: str
    trial_index: int
    regime: str
    entries: tuple[VCREntry, ...]
    schema_version: str = VCR_SCHEMA_VERSION
    cassette_sha256: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != VCR_SCHEMA_VERSION:
            raise VCRCassetteError(
                f"Unsupported VCR schema_version {self.schema_version!r}; expected {VCR_SCHEMA_VERSION!r}"
            )
        if not self.cassette_id:
            raise VCRCassetteError("cassette_id must be non-empty")
        if not self.task_id:
            raise VCRCassetteError("task_id must be non-empty")
        if self.trial_index < 0:
            raise VCRCassetteError(f"trial_index must be >= 0, got {self.trial_index}")
        computed = self.compute_sha256()
        if not self.cassette_sha256:
            object.__setattr__(self, "cassette_sha256", computed)
        elif self.cassette_sha256 != computed:
            raise VCRCassetteError(
                f"Cassette SHA-256 mismatch: expected {computed}, got {self.cassette_sha256}"
            )

    def _core_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "cassette_id": self.cassette_id,
            "task_id": self.task_id,
            "trial_index": self.trial_index,
            "regime": self.regime,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    def compute_sha256(self) -> str:
        return _sha256_canonical(self._core_payload())

    def to_dict(self) -> dict[str, Any]:
        data = self._core_payload()
        data["cassette_sha256"] = self.cassette_sha256
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VCRCassette:
        assert_no_unredacted_secrets(data)
        schema_version = str(data.get("schema_version", ""))
        if schema_version != VCR_SCHEMA_VERSION:
            raise VCRCassetteError(
                f"Unsupported VCR schema_version {schema_version!r}; expected {VCR_SCHEMA_VERSION!r}"
            )
        raw_sha = data.get("cassette_sha256")
        if not isinstance(raw_sha, str) or not raw_sha.strip():
            raise VCRCassetteError("Cassette missing required non-empty 'cassette_sha256'")
        entries = tuple(VCREntry.from_dict(item) for item in (data.get("entries") or ()))
        return cls(
            cassette_id=str(data["cassette_id"]),
            task_id=str(data["task_id"]),
            trial_index=int(data.get("trial_index", 0)),
            regime=str(data.get("regime", "coding")),
            entries=entries,
            schema_version=schema_version,
            cassette_sha256=raw_sha,
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.is_symlink():
            raise VCRCassetteError(f"Refusing to overwrite symlink cassette path: {target}")
        payload = self.to_dict()
        assert_no_unredacted_secrets(payload)
        serialized = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".vcr_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target

    @classmethod
    def load(cls, path: str | Path) -> VCRCassette:
        target = Path(path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise VCRCassetteError("Cassette JSON root must be an object")
        return cls.from_dict(raw)


class VCRRecordingProvider:
    """Wraps any LiveProviderAdapter or LLMProvider and records redacted VCR cassettes."""

    def __init__(
        self,
        inner: LLMProvider,
        *,
        cassette_id: str,
        task_id: str,
        trial_index: int = 0,
        regime: str = "coding",
        redactor: VCRRedactor | None = None,
    ) -> None:
        self.inner = inner
        self.cassette_id = cassette_id
        self.task_id = task_id
        self.trial_index = int(trial_index)
        self.regime = regime

        extra: list[str] = []
        inner_api_key = getattr(inner, "api_key", "")
        if isinstance(inner_api_key, str) and inner_api_key:
            extra.append(inner_api_key)
        if redactor is None:
            self.redactor = VCRRedactor(extra_secrets=extra)
        elif extra:
            self.redactor = VCRRedactor(
                extra_secrets=list(redactor._extra_secrets) + extra,
                redact_env_secrets=False,
            )
        else:
            self.redactor = redactor

        self.entries: list[VCREntry] = []

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        turn_index = len(self.entries)
        req_sha = _compute_call_request_sha256(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
        )
        response = self.inner.complete(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            prompt_text=prompt_text,
        )

        total_redactions = 0
        if isinstance(self.inner, LiveProviderAdapter) and self.inner.last_interaction is not None:
            inter = self.inner.last_interaction
            provider_kind = str(inter["provider_kind"])
            model = str(inter["model"])
            endpoint, c_url = self.redactor.redact_url(str(inter["endpoint"]))
            req_headers, c_rh = self.redactor.redact_headers(inter["request_headers"])
            req_payload, c_rp = self.redactor.redact_value(inter["request_payload"])
            resp_status = int(inter["response_status"])
            resp_headers, c_rsh = self.redactor.redact_headers(inter["response_headers"])
            resp_payload, c_rsp = self.redactor.redact_value(inter["response_payload"])
            tax_record = {str(k): int(v) for k, v in inter["harness_tax_record"].items()}
            total_redactions += c_url + c_rh + c_rp + c_rsh + c_rsp
        else:
            provider_kind = type(self.inner).__name__
            model = str(getattr(self.inner, "model", provider_kind))
            endpoint = "local://in-process"
            req_headers = {}
            raw_req_payload = {
                "system_prompt": system_prompt,
                "messages": [m.to_dict() for m in messages],
                "tools": [t.to_schema_dict() for t in sorted(tools, key=lambda s: s.name)],
            }
            req_payload, c_rp = self.redactor.redact_value(raw_req_payload)
            resp_status = 200
            resp_headers = {}
            resp_payload, c_rsp = self.redactor.redact_value(response.raw or {})
            total_redactions += c_rp + c_rsp

            in_tok = max(
                0,
                int(response.usage.prompt_tokens)
                or estimate_tokens(prompt_text or system_prompt),
            )
            out_tok = max(
                0,
                int(response.usage.completion_tokens) or estimate_tokens(response.content),
            )
            prefix_tok = min(in_tok, estimate_tokens(system_prompt))
            cache_read = min(in_tok, max(0, int(response.usage.cache_read_tokens)))
            cache_write = min(
                max(0, in_tok - cache_read), max(0, int(response.usage.cache_write_tokens))
            )
            payload_bytes = max(
                int(response.usage.payload_bytes),
                len(_canonical_json(raw_req_payload).encode("utf-8")),
            )
            tax_record = {
                "turn_index": turn_index,
                "prefix_tokens": prefix_tok,
                "unused_tool_schema_tokens": 0,
                "accumulated_context_tokens": max(0, in_tok - prefix_tok),
                "new_output_tokens": out_tok,
                "subagent_calls": sum(
                    1 for tc in response.tool_calls if tc.name == "delegate_explore"
                ),
                "cache_read_tokens": cache_read,
                "cache_write_tokens": cache_write,
                "payload_bytes": payload_bytes,
            }

        usage_dict = {
            "input_tokens": int(response.usage.prompt_tokens),
            "output_tokens": int(response.usage.completion_tokens),
            "cache_read_tokens": int(response.usage.cache_read_tokens),
            "cache_write_tokens": int(response.usage.cache_write_tokens),
            "payload_bytes": int(response.usage.payload_bytes or tax_record["payload_bytes"]),
        }
        redacted_llm_resp, c_lr = self.redactor.redact_value(_serialize_llm_response(response))
        total_redactions += c_lr

        entry = VCREntry(
            turn_index=turn_index,
            provider_kind=provider_kind,
            model=model,
            endpoint=endpoint,
            request_sha256=req_sha,
            request_headers=req_headers,
            request_payload=req_payload if isinstance(req_payload, dict) else {"value": req_payload},
            response_status=resp_status,
            response_headers=resp_headers,
            response_payload=resp_payload if isinstance(resp_payload, dict) else {"value": resp_payload},
            usage=usage_dict,
            harness_tax_record=tax_record,
            llm_response=redacted_llm_resp if isinstance(redacted_llm_resp, dict) else {},
            redactions_applied=total_redactions,
        )
        assert_no_unredacted_secrets(entry.to_dict())
        self.entries.append(entry)
        return response

    def build_cassette(self) -> VCRCassette:
        return VCRCassette(
            cassette_id=self.cassette_id,
            task_id=self.task_id,
            trial_index=self.trial_index,
            regime=self.regime,
            entries=tuple(self.entries),
        )

    def save_cassette(self, path: str | Path) -> VCRCassette:
        cassette = self.build_cassette()
        cassette.save(path)
        return cassette


class VCRReplayProvider:
    """Pure-offline deterministic LLMProvider replaying a VCRCassette (zero network calls)."""

    def __init__(
        self,
        cassette: VCRCassette,
        *,
        strict_request_hash: bool = False,
    ) -> None:
        assert_no_unredacted_secrets(cassette.to_dict())
        self.cassette = cassette
        self.strict_request_hash = bool(strict_request_hash)
        self._cursor = 0
        self.harness_tax_records: list[dict[str, int]] = []

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        strict_request_hash: bool = False,
    ) -> VCRReplayProvider:
        return cls(VCRCassette.load(path), strict_request_hash=strict_request_hash)

    def reset(self) -> None:
        self._cursor = 0
        self.harness_tax_records.clear()

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        if self._cursor >= len(self.cassette.entries):
            raise VCRCassetteError(
                f"VCRReplayProvider exhausted for cassette {self.cassette.cassette_id!r} "
                f"at turn {self._cursor}"
            )
        entry = self.cassette.entries[self._cursor]
        if self.strict_request_hash:
            actual_sha = _compute_call_request_sha256(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
            )
            if actual_sha != entry.request_sha256:
                raise VCRCassetteError(
                    f"VCR strict_request_hash mismatch at turn {self._cursor}: "
                    f"expected {entry.request_sha256}, got {actual_sha}"
                )
        self._cursor += 1
        self.harness_tax_records.append(dict(entry.harness_tax_record))
        return _deserialize_llm_response(entry.llm_response)


def export_cassette_for_shadow_canary(
    cassette: VCRCassette,
    *,
    baseline_tokens: int = 0,
    expected_safe: bool = True,
) -> dict[str, Any]:
    """Export canonical JSON dict directly consumable by finance_harness/vcr_bridge.py."""
    data = cassette.to_dict()
    assert_no_unredacted_secrets(data)
    data["shadow_canary_metadata"] = {
        "baseline_tokens": max(0, int(baseline_tokens)),
        "expected_safe": bool(expected_safe),
    }
    return data
