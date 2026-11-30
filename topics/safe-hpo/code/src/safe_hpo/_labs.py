"""Sibling lab ``sys.path`` bootstrapper for ``safe_hpo``.

Allows ``safe_hpo`` to import ``rlvr_grpo_lab``, ``coding_agent_v2``,
``agent_evals``, and ``inference_systems_lab`` directly from the repository
checkout without requiring editable installs or mutating existing labs.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _discover_repo_root() -> Path:
    """Walk upward from this file to locate the ``sebastian-llms`` root."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "topics").is_dir():
            return parent
    return here.parents[5]


REPO_ROOT: Path = _discover_repo_root()

SIBLING_LAB_SRC_PATHS: dict[str, Path] = {
    "rlvr_grpo_lab": REPO_ROOT / "topics" / "rlvr-grpo-lab" / "code" / "src",
    "coding_agent_v2": REPO_ROOT / "topics" / "coding-agents" / "v2" / "src",
    "agent_evals": REPO_ROOT / "topics" / "agent-evals" / "code" / "src",
    "inference_systems_lab": (
        REPO_ROOT / "topics" / "inference-systems-lab" / "code" / "src"
    ),
}


def ensure_lab_paths() -> list[Path]:
    """Idempotently add existing sibling lab ``src/`` roots to ``sys.path``.

    Returns the list of paths newly inserted on this call.
    """
    added: list[Path] = []
    for src_path in SIBLING_LAB_SRC_PATHS.values():
        if src_path.is_dir():
            path_str = str(src_path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
                added.append(src_path)
    return added


__all__ = [
    "REPO_ROOT",
    "SIBLING_LAB_SRC_PATHS",
    "ensure_lab_paths",
]
