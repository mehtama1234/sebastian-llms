"""Tests for unified-diff patching, AST symbol patching, atomic rollback, and path confinement."""

from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent_v2.patching import (
    WorkspaceEscapeError,
    apply_patch_with_rollback,
    apply_unified_diff,
    patch_python_symbol,
    resolve_workspace_path,
)


def test_apply_unified_diff_multi_hunk(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
        "\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "@@ -4,2 +4,2 @@\n"
        " def mul(a: int, b: int) -> int:\n"
        "-    return a + b\n"
        "+    return a * b\n"
    )
    res = apply_unified_diff(tmp_path, diff)
    assert res.ok is True
    assert res.changed_files == ["calc.py"]
    updated = target.read_text(encoding="utf-8")
    assert "return a + b" in updated
    assert "return a * b" in updated


def test_patch_python_symbol_function_method_and_decorator(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text(
        "def deco(fn):\n"
        "    return fn\n"
        "\n"
        "@deco\n"
        "def greet(name: str) -> str:\n"
        "    return f'bad {name}'\n"
        "\n"
        "class Math:\n"
        "    def divide(self, a: float, b: float) -> float:\n"
        "        return a * b\n",
        encoding="utf-8",
    )

    r1 = patch_python_symbol(
        tmp_path,
        "mod.py",
        "greet",
        "@deco\ndef greet(name: str) -> str:\n    return f'hello {name}'",
    )
    assert r1.ok is True

    r2 = patch_python_symbol(
        tmp_path,
        "mod.py",
        "Math.divide",
        "def divide(self, a: float, b: float) -> float:\n    return a / b",
    )
    assert r2.ok is True

    text = target.read_text(encoding="utf-8")
    assert "return f'hello {name}'" in text
    assert "    def divide(self, a: float, b: float) -> float:\n        return a / b" in text


def test_patch_python_symbol_rejects_syntax_error_without_modifying_disk(tmp_path: Path) -> None:
    target = tmp_path / "ok.py"
    orig = "def f(x: int) -> int:\n    return x + 1\n"
    target.write_text(orig, encoding="utf-8")

    res = patch_python_symbol(tmp_path, "ok.py", "f", "def f(x: int) ->\n    return x")
    assert res.ok is False
    assert "SyntaxError" in (res.error or "")
    assert target.read_text(encoding="utf-8") == orig


def test_apply_patch_with_rollback_restores_on_failed_verification(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    orig = "def value() -> int:\n    return 1\n"
    target.write_text(orig, encoding="utf-8")

    res = apply_patch_with_rollback(
        tmp_path,
        lambda: patch_python_symbol(tmp_path, "app.py", "value", "def value() -> int:\n    return 999"),
        affected_paths=["app.py"],
        verify_fn=lambda: (False, "test_value failed"),
        rollback_on_failure=True,
    )
    assert res.ok is False
    assert res.rolled_back is True
    assert target.read_text(encoding="utf-8") == orig


def test_workspace_confinement_blocks_traversal_and_symlink_escape(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    symlink = ws / "escape_link.txt"
    symlink.symlink_to(outside)

    with pytest.raises(WorkspaceEscapeError):
        resolve_workspace_path(ws, "../secret.txt")

    with pytest.raises(WorkspaceEscapeError):
        resolve_workspace_path(ws, "escape_link.txt")

    res = apply_unified_diff(
        ws,
        "--- a/../secret.txt\n+++ b/../secret.txt\n@@ -1 +1 @@\n-TOP_SECRET\n+PWNED\n",
    )
    assert res.ok is False
    assert outside.read_text(encoding="utf-8") == "TOP_SECRET"
