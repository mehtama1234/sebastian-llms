from pathlib import Path

from coding_agent_v1.models import ToolKind, ToolRequest
from coding_agent_v1.tools import execute_tool


def test_execute_read_file_reads_workspace_file(tmp_path: Path) -> None:
    file_path = tmp_path / "README.md"
    file_path.write_text("hello world", encoding="utf-8")

    result = execute_tool(
        ToolRequest(
            name="read_file",
            kind=ToolKind.READ_ONLY,
            target="README.md",
            args={"max_chars": "100"},
        ),
        tmp_path,
    )

    assert result.ok is True
    assert "hello world" in result.output


def test_execute_search_code_finds_pattern(tmp_path: Path) -> None:
    file_path = tmp_path / "app.py"
    file_path.write_text("print('target')\n", encoding="utf-8")

    result = execute_tool(
        ToolRequest(
            name="search_code",
            kind=ToolKind.READ_ONLY,
            target=".",
            args={"pattern": "target"},
        ),
        tmp_path,
    )

    assert result.ok is True
    assert "app.py:1:" in result.output


def test_execute_search_code_ignores_runtime_artifacts(tmp_path: Path) -> None:
    source = tmp_path / "app.py"
    cache_dir = tmp_path / ".pytest_cache" / "v"
    source.write_text("print('target')\n", encoding="utf-8")
    cache_dir.mkdir(parents=True)
    (cache_dir / "cache.txt").write_text("target\n", encoding="utf-8")

    result = execute_tool(
        ToolRequest(
            name="search_code",
            kind=ToolKind.READ_ONLY,
            target=".",
            args={"pattern": "target"},
        ),
        tmp_path,
    )

    assert result.ok is True
    assert "app.py:1:" in result.output
    assert ".pytest_cache" not in result.output


def test_execute_edit_file_replaces_unique_text(tmp_path: Path) -> None:
    file_path = tmp_path / "config.txt"
    file_path.write_text("alpha=1\n", encoding="utf-8")

    result = execute_tool(
        ToolRequest(
            name="edit_file",
            kind=ToolKind.FILE_EDIT,
            target="config.txt",
            args={"old_text": "alpha=1", "new_text": "alpha=2"},
        ),
        tmp_path,
    )

    assert result.ok is True
    assert file_path.read_text(encoding="utf-8") == "alpha=2\n"


def test_execute_rename_symbol_in_file_replaces_exact_symbol_matches(tmp_path: Path) -> None:
    file_path = tmp_path / "calc.py"
    file_path.write_text(
        "def add(a, b):\n    total = add_impl(a, b)\n    return total\n",
        encoding="utf-8",
    )

    result = execute_tool(
        ToolRequest(
            name="rename_symbol_in_file",
            kind=ToolKind.FILE_EDIT,
            target="calc.py",
            args={"old_name": "add", "new_name": "plus"},
        ),
        tmp_path,
    )

    assert result.ok is True
    assert "calc.py" in result.output
    updated = file_path.read_text(encoding="utf-8")
    assert "def plus(a, b):" in updated
    assert "add_impl" in updated


def test_execute_run_command_runs_inside_workspace(tmp_path: Path) -> None:
    result = execute_tool(
        ToolRequest(
            name="run_command",
            kind=ToolKind.COMMAND,
            target=".",
            args={"command": "python3 -c \"print('ok')\""},
        ),
        tmp_path,
    )

    assert result.ok is True
    assert "ok" in result.output


def test_execute_run_command_returns_failed_tool_result_on_timeout(tmp_path: Path) -> None:
    result = execute_tool(
        ToolRequest(
            name="run_command",
            kind=ToolKind.COMMAND,
            target=".",
            args={"command": "python3 -c \"import time; time.sleep(2)\"", "timeout_seconds": "0.1"},
        ),
        tmp_path,
    )

    assert result.ok is False
    assert "timed out" in result.output.lower()


def test_execute_run_command_preserves_venv_caches_and_ignores_echo_pytest(tmp_path: Path) -> None:
    venv_cache = tmp_path / ".venv" / "lib" / "__pycache__"
    venv_cache.mkdir(parents=True)
    venv_pyc = venv_cache / "mod.pyc"
    venv_pyc.write_bytes(b"pyc")

    app_cache = tmp_path / "__pycache__"
    app_cache.mkdir()
    app_pyc = app_cache / "app.pyc"
    app_pyc.write_bytes(b"pyc")

    echo_result = execute_tool(
        ToolRequest(
            name="run_command",
            kind=ToolKind.COMMAND,
            target=".",
            args={"command": "echo pytest"},
        ),
        tmp_path,
    )
    assert echo_result.ok is True
    assert app_pyc.exists()
    assert venv_pyc.exists()

    pytest_result = execute_tool(
        ToolRequest(
            name="run_command",
            kind=ToolKind.COMMAND,
            target=".",
            args={"command": "pytest --version"},
        ),
        tmp_path,
    )
    assert pytest_result.ok is True
    assert not app_pyc.exists()
    assert venv_pyc.exists()


def test_execute_edit_and_rename_work_with_symlinked_workspace_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir()
    link_root = tmp_path / "link"
    link_root.symlink_to(real_root)
    (real_root / "mod.py").write_text("def old_fn():\n    return 1\n", encoding="utf-8")

    edit_res = execute_tool(
        ToolRequest(
            name="edit_file",
            kind=ToolKind.FILE_EDIT,
            target="mod.py",
            args={"old_text": "return 1", "new_text": "return 2"},
        ),
        link_root,
    )
    assert edit_res.ok is True

    rename_res = execute_tool(
        ToolRequest(
            name="rename_symbol_in_file",
            kind=ToolKind.FILE_EDIT,
            target="mod.py",
            args={"old_name": "old_fn", "new_name": "new_fn"},
        ),
        link_root,
    )
    assert rename_res.ok is True
    assert "def new_fn():" in (real_root / "mod.py").read_text(encoding="utf-8")

