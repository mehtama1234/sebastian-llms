"""API-key and RBAC security dependency for Sovereign Agent OS."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from fastapi import Header, HTTPException, Request

from app.audit import audit_logger

ROLE_RANK: dict[str, int] = {
    "viewer": 1,
    "operator": 2,
    "admin": 3,
}

DEFAULT_API_KEYS = "viewer-key:viewer,operator-key:operator,admin-key:admin"


@dataclass(frozen=True)
class Principal:
    actor: str
    role: str
    auth_mode: str


def get_auth_mode() -> str:
    mode = os.environ.get("SOVEREIGN_AUTH_MODE", "open").strip().lower()
    return "enforced" if mode == "enforced" else "open"


def parse_api_keys() -> dict[str, str]:
    raw = os.environ.get("SOVEREIGN_API_KEYS", DEFAULT_API_KEYS)
    mapping: dict[str, str] = {}
    for item in raw.split(","):
        part = item.strip()
        if not part or ":" not in part:
            continue
        key, role = part.split(":", 1)
        key = key.strip()
        role = role.strip().lower()
        if key and role in ROLE_RANK:
            mapping[key] = role
    return mapping


def require_role(min_role: str) -> Callable[..., Principal]:
    if min_role not in ROLE_RANK:
        raise ValueError(f"Unknown role: {min_role!r}")
    required_rank = ROLE_RANK[min_role]

    def _dependency(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> Principal:
        auth_mode = get_auth_mode()
        key_map = parse_api_keys()
        resource = f"{request.method} {request.url.path}"

        if auth_mode == "open":
            if x_api_key and x_api_key in key_map:
                role = key_map[x_api_key]
                return Principal(actor=f"key:{role}", role=role, auth_mode="open")
            return Principal(actor="local-demo", role="admin", auth_mode="open")

        # Enforced mode: valid X-API-Key required
        if not x_api_key or x_api_key not in key_map:
            audit_logger.record(
                actor="anonymous",
                role="none",
                action="auth_denied",
                resource=resource,
                outcome="401_unauthorized",
                details={"reason": "missing_or_invalid_api_key", "required_role": min_role},
            )
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid X-API-Key header (SOVEREIGN_AUTH_MODE=enforced).",
            )

        role = key_map[x_api_key]
        if ROLE_RANK[role] < required_rank:
            audit_logger.record(
                actor=f"key:{role}",
                role=role,
                action="auth_denied",
                resource=resource,
                outcome="403_forbidden",
                details={"reason": "insufficient_role", "required_role": min_role},
            )
            raise HTTPException(
                status_code=403,
                detail=f"Role '{role}' is insufficient; '{min_role}' or higher is required.",
            )

        return Principal(actor=f"key:{role}", role=role, auth_mode="enforced")

    return _dependency
