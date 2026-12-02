"""Deferred SKILL.md progressive loader (2609.00006 9/11 standard)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_UNSAFE_SKILL_NAME_RE = re.compile(r"[/\\\x00]|^\.\.?$|\.\.")


@dataclass(slots=True, frozen=True)
class SkillMetadata:
    """Compact metadata for a discovered SKILL.md file."""

    name: str
    description: str
    path: Path


def _is_safe_skill_name(name: str) -> bool:
    if not isinstance(name, str):
        return False
    cleaned = name.strip()
    if not cleaned:
        return False
    if _UNSAFE_SKILL_NAME_RE.search(cleaned):
        return False
    return True


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1].strip()
    return value


def _parse_skill_metadata(text: str, fallback_name: str) -> tuple[str, str]:
    """Parse YAML frontmatter (name, description) or fall back to first heading/summary line."""
    frontmatter: dict[str, str] = {}
    body = text

    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        closing_idx: int | None = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                closing_idx = idx
                break
        if closing_idx is not None:
            fm_lines = lines[1:closing_idx]
            body = "\n".join(lines[closing_idx + 1 :])
            current_key: str | None = None
            for raw_line in fm_lines:
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if raw_line.startswith((" ", "\t")) and current_key is not None:
                    prev = frontmatter.get(current_key, "")
                    frontmatter[current_key] = f"{prev} {stripped}".strip()
                    continue
                if ":" in raw_line:
                    key, _, val = raw_line.partition(":")
                    k = key.strip().lower()
                    v = _strip_quotes(val)
                    if v in {">", "|", ">-", "|-"}:
                        frontmatter[k] = ""
                        current_key = k
                    else:
                        frontmatter[k] = v
                        current_key = k

    name = frontmatter.get("name", "").strip() or fallback_name
    description = " ".join(frontmatter.get("description", "").split())

    if not description:
        for line in body.splitlines():
            candidate = line.strip()
            if not candidate:
                continue
            if candidate.startswith("#"):
                candidate = candidate.lstrip("#").strip()
            if candidate:
                description = " ".join(candidate.split())
                break

    if not description:
        description = f"Instructions for {name}"
    if len(description) > 160:
        description = description[:157].rstrip() + "..."

    return name, description


class SkillRegistry:
    """Scans a workspace skills directory for `*/SKILL.md` with strict containment.

    Only compact 1-line triggers (`- <name>: <description>`) are rendered into the
    static system prefix; full `SKILL.md` bodies are hydrated on demand via `load_skill`.
    """

    def __init__(self, skills_dir: Path) -> None:
        self._raw_skills_dir = skills_dir
        self._skills: dict[str, SkillMetadata] = {}
        self.skills_dir = skills_dir.resolve() if skills_dir.exists() else skills_dir
        self._scan()

    def _is_strictly_contained(self, candidate: Path) -> bool:
        if candidate.is_symlink():
            return False
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return False
        try:
            resolved.relative_to(self.skills_dir)
        except ValueError:
            return False
        return True

    def _scan(self) -> None:
        if self._raw_skills_dir.is_symlink():
            return
        if not self._raw_skills_dir.exists() or not self._raw_skills_dir.is_dir():
            return
        self.skills_dir = self._raw_skills_dir.resolve()

        for entry in sorted(self.skills_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not self._is_strictly_contained(entry):
                continue
            skill_file = entry / "SKILL.md"
            if not skill_file.exists() or skill_file.is_symlink() or not skill_file.is_file():
                continue
            if not self._is_strictly_contained(skill_file):
                continue
            text = skill_file.read_text(encoding="utf-8", errors="replace")
            name, description = _parse_skill_metadata(text, fallback_name=entry.name)
            if not _is_safe_skill_name(name):
                continue
            self._skills[name] = SkillMetadata(
                name=name,
                description=description,
                path=skill_file.resolve(),
            )

    def list_skills(self) -> list[SkillMetadata]:
        """Return discovered skills sorted deterministically by name."""
        return [self._skills[name] for name in sorted(self._skills)]

    def get(self, name: str) -> SkillMetadata | None:
        if not _is_safe_skill_name(name):
            return None
        return self._skills.get(name.strip())

    def render_compact_index(self) -> str:
        """Render compact 1-line skill triggers for the static system prefix."""
        items = self.list_skills()
        if not items:
            return ""
        lines = [
            "AVAILABLE SKILLS (call load_skill(name) to load full instructions on demand):"
        ]
        for meta in items:
            lines.append(f"- {meta.name}: {meta.description}")
        return "\n".join(lines)

    def load_skill(self, name: str) -> str:
        """Hydrate the full SKILL.md body for `name`, rejecting unknown or traversal names."""
        if not _is_safe_skill_name(name):
            raise ValueError(f"Invalid or unsafe skill name: {name!r}")
        cleaned = name.strip()
        meta = self._skills.get(cleaned)
        if meta is None:
            raise KeyError(f"Unknown skill: {cleaned}")
        if not self._is_strictly_contained(meta.path):
            raise ValueError(f"Skill path escapes skills_dir: {cleaned}")
        return meta.path.read_text(encoding="utf-8", errors="replace").strip()
