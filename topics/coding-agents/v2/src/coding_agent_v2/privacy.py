"""Main vs. Group session privacy gateway (OpenClaw pattern)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal, Sequence

SessionScope = Literal["main", "group"]

REDACTED_MARKER = "[REDACTED:PRIVATE_NOTE]"


class PrivacyViolationError(PermissionError):
    """Raised when private main-scoped content is passed into group-scoped context."""


@dataclass(slots=True, frozen=True)
class MemoryNote:
    note_id: str
    scope: SessionScope
    content: str
    tags: tuple[str, ...] = ()


class SessionPrivacyGateway:
    """Isolates main-scoped private notes from group-scoped shared session context.

    Guarantees:
    - Private (`main`) notes are stored separately from shared (`group`) notes.
    - Private notes are NEVER injected into `group`-scoped prompts.
    - Attempts to pass private note content into `group`-scoped context are blocked or redacted.
    """

    def __init__(
        self,
        *,
        session_scope: SessionScope = "main",
        private_notes: Sequence[str] = (),
        shared_notes: Sequence[str] = (),
    ) -> None:
        if session_scope not in ("main", "group"):
            raise ValueError(
                f"Invalid session_scope {session_scope!r}; expected 'main' or 'group'."
            )
        self.session_scope: SessionScope = session_scope
        self._private_notes: list[MemoryNote] = []
        self._shared_notes: list[MemoryNote] = []

        for text in private_notes:
            self.add_private_note(text)
        for text in shared_notes:
            self.add_shared_note(text, block_on_private_leak=True)

    @property
    def private_notes(self) -> tuple[MemoryNote, ...]:
        return tuple(self._private_notes)

    @property
    def shared_notes(self) -> tuple[MemoryNote, ...]:
        return tuple(self._shared_notes)

    def add_private_note(
        self, content: str, *, tags: Sequence[str] = ()
    ) -> MemoryNote:
        """Store a private note accessible only in `main` sessions."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Private note content must be non-empty.")
        note = MemoryNote(
            note_id=f"priv-{uuid.uuid4().hex[:8]}",
            scope="main",
            content=cleaned,
            tags=tuple(tags),
        )
        self._private_notes.append(note)
        return note

    def _find_leaked_private_notes(self, text: str) -> list[MemoryNote]:
        if not text or not self._private_notes:
            return []
        leaked: list[MemoryNote] = []
        for note in self._private_notes:
            if note.content in text:
                leaked.append(note)
        return leaked

    def add_shared_note(
        self,
        content: str,
        *,
        tags: Sequence[str] = (),
        block_on_private_leak: bool = True,
    ) -> MemoryNote:
        """Store a shared note visible in both `main` and `group` sessions.

        If `content` contains any `main`-scoped private note, raises `PrivacyViolationError`
        when `block_on_private_leak=True`, or redacts the private content otherwise.
        """
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Shared note content must be non-empty.")
        leaked = self._find_leaked_private_notes(cleaned)
        if leaked:
            if block_on_private_leak:
                raise PrivacyViolationError(
                    "Blocked attempt to add private main-scoped note content into group shared context."
                )
            cleaned, _ = self.redact_for_scope(cleaned, scope="group")
        note = MemoryNote(
            note_id=f"shared-{uuid.uuid4().hex[:8]}",
            scope="group",
            content=cleaned,
            tags=tuple(tags),
        )
        self._shared_notes.append(note)
        return note

    def redact_for_scope(
        self, text: str, *, scope: SessionScope | None = None
    ) -> tuple[str, int]:
        """Redact any private note substrings when rendering for a `group` session."""
        effective_scope = scope or self.session_scope
        if effective_scope == "main" or not text or not self._private_notes:
            return text, 0

        redacted = text
        count = 0
        # Replace longest private entries first to prevent partial-substring artifacts.
        ordered_notes = sorted(
            self._private_notes, key=lambda n: len(n.content), reverse=True
        )
        for note in ordered_notes:
            if note.content in redacted:
                occurrences = redacted.count(note.content)
                redacted = redacted.replace(note.content, REDACTED_MARKER)
                count += occurrences
        return redacted, count

    def sanitize_group_input(self, text: str, *, block: bool = False) -> str:
        """Guard text destined for group context by blocking or redacting private leaks."""
        leaked = self._find_leaked_private_notes(text)
        if leaked and block:
            raise PrivacyViolationError(
                "Blocked private main-scoped content from entering group-scoped context."
            )
        redacted, _ = self.redact_for_scope(text, scope="group")
        return redacted

    def get_visible_notes(
        self, *, scope: SessionScope | None = None
    ) -> list[MemoryNote]:
        """Return only the notes permitted for `scope` (`group` never receives `main` notes)."""
        effective_scope = scope or self.session_scope
        if effective_scope == "group":
            return list(self._shared_notes)
        return [*self._shared_notes, *self._private_notes]

    def render_context(self, *, scope: SessionScope | None = None) -> str:
        """Render a deterministic, scope-enforced context block for prompt injection."""
        effective_scope = scope or self.session_scope
        visible = self.get_visible_notes(scope=effective_scope)
        lines = [f"SESSION CONTEXT (scope={effective_scope}):"]
        if not visible:
            lines.append("- (no notes)")
        else:
            for note in visible:
                tag_suffix = f" [tags={','.join(note.tags)}]" if note.tags else ""
                lines.append(f"- [{note.scope}] {note.content}{tag_suffix}")
        rendered = "\n".join(lines)
        if effective_scope == "group":
            rendered, _ = self.redact_for_scope(rendered, scope="group")
        return rendered
