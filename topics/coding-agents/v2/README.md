# Coding Agent v2 (`coding_agent_v2`)

Zero-dependency Python 3.11+ multi-turn coding agent runtime implementing:

- **Multi-turn tool-calling loop** (`loop.py`): bounded `max_steps` & token budget, loop detection, diagnose/inspect read-only safety gate, post-edit verification with automatic rollback.
- **Prefix-stable prompting & structured compaction** (`prompting.py`): byte-identical static prefix (`system` + canonical sorted `tools` + static `repo` manifest) vs. `prefix_breaking` anti-pattern baseline, deterministic `CompactionCheckpoint` compaction, and Contract 2 `export_prompt_trace()` compatible with `inference_systems_lab.radix_cache`.
- **Provider-agnostic LLM interface** (`providers.py`): `OpenAICompatibleProvider` and `AnthropicCompatibleProvider` (stdlib `urllib.request` with offline-testable wire-format builders/parsers and injectable transport), plus `ScriptedProvider`, `ReplayProvider`, `RecordingProvider`, and `LocalRuleGuidedProvider`.
- **Unified-diff & AST-aware Python patching** (`patching.py`): pure-Python multi-hunk unified diff patcher, `ast`-based function/class/method symbol patcher, workspace & symlink confinement, atomic `os.replace` writes, and `WorkspaceSnapshot` automatic rollback on syntax or verification failure.
- **Isolated execution sandbox** (`sandbox.py`): `SubprocessSandbox` with cwd confinement, symlink escape guard, destructive-command guard, secret-stripped environment, clamped `resource.setrlimit`, timeout, and output byte caps; plus optional `DockerSandbox` backend.
- **Trace schema v1 export & validation** (`trace_export.py`): emits and self-validates traces against `topics/agent-evals/evals/datasets/trace-schema-v1.json`.

## Quickstart

```bash
# Run the self-contained multi-turn demo (bug-fix + rollback + prefix-stable vs prefix-breaking trace export)
PYTHONPATH=src python3 -m coding_agent_v2.cli --demo

# Run the test suite
pytest -v
```
