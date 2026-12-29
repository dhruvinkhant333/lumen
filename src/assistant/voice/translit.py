"""No-op shim kept for backward compatibility (runtime is strictly English-only)."""

from __future__ import annotations


def devanagari_to_roman(text: str) -> str:
    """Return text unchanged in English-only mode."""
    return str(text or "")
