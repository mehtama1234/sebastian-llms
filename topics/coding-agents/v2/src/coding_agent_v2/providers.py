"""Provider-agnostic LLM interfaces: OpenAI, Anthropic, Scripted, Replay, Recording, and LocalRuleGuided."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from .models import LLMResponse, Message, TokenUsage, ToolCall, ToolSpec
from .prompting import estimate_tokens

TransportFn = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def _default_http_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any]
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


class LLMProvider(Protocol):
    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse: ...


class OpenAICompatibleProvider:
    """OpenAI Chat Completions wire-format provider with offline-testable builder/parser."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        transport: TransportFn | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._transport = transport or _default_http_transport

    def build_request_payload(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> dict[str, Any]:
        wire_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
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
                                    "arguments": json.dumps(
                                        tc.arguments, sort_keys=True
                                    ),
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
                    "parameters": spec.parameters
                    or {"type": "object", "properties": {}},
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
        return payload

    def parse_response_payload(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("OpenAI response payload missing 'choices'")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = str(choice.get("finish_reason") or "stop")

        tool_calls: list[ToolCall] = []
        for idx, raw_tc in enumerate(message.get("tool_calls") or []):
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = {"_raw_arguments": raw_args}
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

        raw_usage = data.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        )
        return LLMResponse(
            content=str(content),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw=data,
        )

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        payload = self.build_request_payload(
            system_prompt=system_prompt, messages=messages, tools=tools
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/chat/completions"
        data = self._transport(url, headers, payload)
        return self.parse_response_payload(data)


class AnthropicCompatibleProvider:
    """Anthropic Messages API wire-format provider with prompt caching support."""

    def __init__(
        self,
        *,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: str = "",
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        enable_prompt_cache: bool = True,
        transport: TransportFn | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.enable_prompt_cache = enable_prompt_cache
        self._transport = transport or _default_http_transport

    def build_request_payload(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> dict[str, Any]:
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
                "input_schema": spec.parameters
                or {"type": "object", "properties": {}},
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
        return payload

    def parse_response_payload(self, data: dict[str, Any]) -> LLMResponse:
        if data.get("type") == "error" or "error" in data:
            err = data.get("error")
            if isinstance(err, dict):
                err_type = err.get("type", "error")
                err_msg = err.get("message", str(err))
                raise ValueError(f"Anthropic API error ({err_type}): {err_msg}")
            raise ValueError(f"Anthropic API error: {err!r}")
        if "content" not in data or not isinstance(data["content"], list):
            raise ValueError("Anthropic response missing required 'content' list")
        blocks = data["content"]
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

        raw_usage = data.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(raw_usage.get("input_tokens", 0)),
            completion_tokens=int(raw_usage.get("output_tokens", 0)),
        )
        return LLMResponse(
            content="\n".join(part for part in text_parts if part),
            tool_calls=tool_calls,
            finish_reason=str(data.get("stop_reason") or "end_turn"),
            usage=usage,
            raw=data,
        )

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        payload = self.build_request_payload(
            system_prompt=system_prompt, messages=messages, tools=tools
        )
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        url = f"{self.base_url}/v1/messages"
        data = self._transport(url, headers, payload)
        return self.parse_response_payload(data)


ScriptStep = LLMResponse | Callable[[int, Sequence[Message]], LLMResponse]


class ScriptedProvider:
    """Deterministic scripted provider for unit/integration tests."""

    def __init__(self, responses: Sequence[ScriptStep]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._index = 0

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        turn_idx = self._index
        self.calls.append(
            {
                "turn_index": turn_idx,
                "system_prompt": system_prompt,
                "messages": [m.to_dict() for m in messages],
                "tool_names": [t.name for t in tools],
                "prompt_text": prompt_text,
            }
        )
        if self._index >= len(self._responses):
            return LLMResponse(
                content="No more scripted responses available.",
                tool_calls=[],
                finish_reason="stop",
                usage=TokenUsage(
                    prompt_tokens=estimate_tokens(prompt_text or system_prompt),
                    completion_tokens=8,
                ),
            )
        step = self._responses[self._index]
        self._index += 1
        resp = step(turn_idx, messages) if callable(step) else step
        if resp.usage.prompt_tokens == 0 and prompt_text:
            resp.usage.prompt_tokens = estimate_tokens(prompt_text)
        if resp.usage.completion_tokens == 0:
            resp.usage.completion_tokens = max(
                4, estimate_tokens(resp.content) + 12 * len(resp.tool_calls)
            )
        return resp


class RecordingProvider:
    """Wraps any LLMProvider and records request hashes + responses for deterministic replay."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner = inner
        self.entries: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        resp = self.inner.complete(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            prompt_text=prompt_text,
        )
        prompt_hash = hashlib.sha256(
            (prompt_text or system_prompt).encode("utf-8")
        ).hexdigest()
        self.entries.append(
            {
                "turn_index": len(self.entries),
                "prompt_hash": prompt_hash,
                "response": {
                    "content": resp.content,
                    "finish_reason": resp.finish_reason,
                    "usage": resp.usage.to_dict(),
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                        for tc in resp.tool_calls
                    ],
                },
            }
        )
        return resp

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.entries, indent=2), encoding="utf-8")


class ReplayProvider:
    """Replays previously recorded LLMResponse entries offline."""

    def __init__(
        self,
        entries: Sequence[dict[str, Any]],
        *,
        strict_prompt_hash: bool = False,
    ) -> None:
        self._entries = list(entries)
        self.strict_prompt_hash = strict_prompt_hash
        self._index = 0

    @classmethod
    def from_file(
        cls, path: Path, *, strict_prompt_hash: bool = False
    ) -> ReplayProvider:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data, strict_prompt_hash=strict_prompt_hash)

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        if self._index >= len(self._entries):
            raise IndexError(
                f"ReplayProvider exhausted at turn {self._index} "
                f"(only {len(self._entries)} recorded entries)"
            )
        entry = self._entries[self._index]
        self._index += 1

        if self.strict_prompt_hash and "prompt_hash" in entry:
            actual_hash = hashlib.sha256(
                (prompt_text or system_prompt).encode("utf-8")
            ).hexdigest()
            if actual_hash != entry["prompt_hash"]:
                raise ValueError(
                    f"ReplayProvider prompt_hash mismatch at turn {self._index - 1}: "
                    f"expected {entry['prompt_hash']}, got {actual_hash}"
                )

        raw_resp = entry["response"]
        tool_calls = [
            ToolCall(
                id=str(tc["id"]),
                name=str(tc["name"]),
                arguments=dict(tc.get("arguments") or {}),
            )
            for tc in raw_resp.get("tool_calls") or []
        ]
        raw_usage = raw_resp.get("usage") or {}
        return LLMResponse(
            content=str(raw_resp.get("content") or ""),
            tool_calls=tool_calls,
            finish_reason=str(raw_resp.get("finish_reason") or "stop"),
            usage=TokenUsage(
                prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
                completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            ),
        )


class LocalRuleGuidedProvider:
    """Offline heuristic multi-turn solver that inspects real pytest tracebacks and source files."""

    def __init__(self, *, task_class: str = "fix") -> None:
        self.task_class = task_class
        self._call_seq = 0
        self._stage = "start"
        self._failing_file: str | None = None
        self._failing_symbol: str | None = None
        self._last_read_content: str = ""
        self._last_pytest_output: str = ""
        self._patched_once = False

    def _next_id(self) -> str:
        self._call_seq += 1
        return f"local_call_{self._call_seq}"

    def _ingest_tool_outputs(self, messages: Sequence[Message]) -> None:
        for msg in reversed(messages):
            if msg.role != "tool":
                continue
            if msg.tool_name == "run_command":
                self._last_pytest_output = msg.content
                break
            if msg.tool_name == "read_file":
                self._last_read_content = msg.content
                break

    @staticmethod
    def _extract_target_from_traceback(output: str) -> tuple[str | None, str | None]:
        # Look for non-test relative .py file and function name in pytest traceback
        file_match = re.findall(r"([A-Za-z0-9_./-]+\.py):(\d+):", output)
        chosen_file: str | None = None
        for fname, _ in file_match:
            if fname.startswith("/") or "site-packages" in fname:
                continue
            if not Path(fname).name.startswith("test_"):
                chosen_file = fname
                break
        if chosen_file is None:
            # Fallback: look for `from <module> import <sym>` in failing test output
            imp_match = re.search(r"from\s+([A-Za-z_][A-Za-z0-9_]*)\s+import\s+([A-Za-z_][A-Za-z0-9_]*)", output)
            if imp_match:
                chosen_file = f"{imp_match.group(1)}.py"
        sym_match = re.search(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", output)
        if not sym_match:
            sym_match = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", output)
        return chosen_file, (sym_match.group(1) if sym_match else None)

    @staticmethod
    def _infer_arithmetic_fix(source: str, pytest_output: str) -> tuple[str, str] | None:
        """Inspect simple arithmetic/comparison bugs evidenced by failing pytest assertions."""
        # Pattern 1: `return a - b` when assertion expects sum (e.g. assert add(2, 3) == 5, got -1)
        if "return a - b" in source and "assert " in pytest_output:
            m = re.search(r"def\s+(\w+)\s*\([^)]*\)[^:]*:\s*\n\s+return a - b", source)
            if m:
                fn = m.group(1)
                new_src = f"def {fn}(a: int, b: int) -> int:\n    return a + b"
                # Preserve exact signature from source
                sig_match = re.search(rf"(def\s+{re.escape(fn)}\s*\([^)]*\)[^:]*:)", source)
                if sig_match:
                    new_src = f"{sig_match.group(1)}\n    return a + b"
                return fn, new_src

        # Pattern 2: `return subtotal - tax` when expecting `subtotal + tax`
        if "return subtotal - tax" in source:
            m = re.search(r"(def\s+(\w+)\s*\([^)]*\)[^:]*:)", source)
            if m:
                fn = m.group(2)
                return fn, f"{m.group(1)}\n    tax = subtotal * rate\n    return subtotal + tax"

        # Pattern 3: off-by-one `<` vs `<=` or `>` vs `>=`
        if "return total - discount" in source and "assert" in pytest_output:
            m = re.search(r"(def\s+(\w+)\s*\([^)]*\)[^:]*:)", source)
            if m:
                return m.group(2), f"{m.group(1)}\n    return max(0.0, total - discount)"
        return None

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        self._ingest_tool_outputs(messages)
        est_prompt = estimate_tokens(prompt_text or system_prompt)

        if self._stage == "start":
            self._stage = "reproduced"
            return LLMResponse(
                content="First, reproduce the failure by running pytest.",
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="run_command",
                        arguments={"command": "python3 -m pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=24),
            )

        if self._stage == "reproduced":
            if "passed" in self._last_pytest_output and "failed" not in self._last_pytest_output:
                self._stage = "done"
                return LLMResponse(
                    content="All tests already pass.",
                    tool_calls=[
                        ToolCall(
                            id=self._next_id(),
                            name="finish",
                            arguments={"summary": "Verified all tests pass."},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=20),
                )
            fname, sym = self._extract_target_from_traceback(self._last_pytest_output)
            self._failing_file = fname
            self._failing_symbol = sym
            if fname:
                self._stage = "inspected"
                return LLMResponse(
                    content=f"Inspecting failing source file {fname}.",
                    tool_calls=[
                        ToolCall(
                            id=self._next_id(),
                            name="read_file",
                            arguments={"path": fname},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=22),
                )
            # If traceback only referenced a test file, read it to discover imported module
            test_match = re.search(r"([A-Za-z0-9_./-]*test_[A-Za-z0-9_]+\.py)", self._last_pytest_output)
            if test_match:
                self._stage = "read_test"
                return LLMResponse(
                    content=f"Reading failing test {test_match.group(1)} to locate source module.",
                    tool_calls=[
                        ToolCall(
                            id=self._next_id(),
                            name="read_file",
                            arguments={"path": test_match.group(1)},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=22),
                )
            self._stage = "inspected"
            return LLMResponse(
                content="Listing workspace files to locate the source module.",
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="list_files",
                        arguments={"path": "."},
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=20),
            )

        if self._stage == "read_test":
            imp_match = re.search(
                r"from\s+([A-Za-z_][A-Za-z0-9_]*)\s+import\s+([A-Za-z_][A-Za-z0-9_]*)",
                self._last_read_content,
            )
            if imp_match:
                self._failing_file = f"{imp_match.group(1)}.py"
                self._failing_symbol = imp_match.group(2)
                self._stage = "inspected"
                return LLMResponse(
                    content=f"Inspecting imported source module {self._failing_file}.",
                    tool_calls=[
                        ToolCall(
                            id=self._next_id(),
                            name="read_file",
                            arguments={"path": self._failing_file},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=22),
                )
            self._stage = "inspected"

        if self._stage == "inspected":
            if self.task_class in {"diagnose", "inspect"}:
                self._stage = "done"
                target = self._failing_file or "workspace"
                return LLMResponse(
                    content=f"Diagnosed failure in {target} without modifying any files.",
                    tool_calls=[
                        ToolCall(
                            id=self._next_id(),
                            name="finish",
                            arguments={
                                "summary": f"Diagnosed failure in {target} (read-only; zero files modified)."
                            },
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=28),
                )

            if self._failing_file and not self._patched_once:
                inferred = self._infer_arithmetic_fix(
                    self._last_read_content, self._last_pytest_output
                )
                if inferred is not None:
                    sym_name, new_source = inferred
                    self._patched_once = True
                    self._stage = "verified"
                    return LLMResponse(
                        content=f"Patching symbol {sym_name} in {self._failing_file}.",
                        tool_calls=[
                            ToolCall(
                                id=self._next_id(),
                                name="patch_python_symbol",
                                arguments={
                                    "path": self._failing_file,
                                    "symbol": sym_name,
                                    "new_source": new_source,
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                        usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=38),
                    )
            self._stage = "done"
            return LLMResponse(
                content="Unable to infer a safe deterministic patch automatically.",
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="finish",
                        arguments={"summary": "Stopped after inspection without unsafe edit."},
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=24),
            )

        if self._stage == "verified":
            self._stage = "final"
            return LLMResponse(
                content="Rerunning pytest to verify the patch.",
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="run_command",
                        arguments={"command": "python3 -m pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=20),
            )

        self._stage = "done"
        passed = (
            "passed" in self._last_pytest_output
            and "failed" not in self._last_pytest_output
        )
        summary = (
            f"Fixed {self._failing_file} and verified green pytest run."
            if passed
            else f"Patch attempted on {self._failing_file}, but tests still report failures."
        )
        return LLMResponse(
            content=summary,
            tool_calls=[
                ToolCall(
                    id=self._next_id(),
                    name="finish",
                    arguments={"summary": summary},
                )
            ],
            finish_reason="tool_calls",
            usage=TokenUsage(prompt_tokens=est_prompt, completion_tokens=26),
        )
