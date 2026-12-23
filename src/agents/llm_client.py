"""Thin wrapper around Anthropic's SDK with a no-key fallback.

If ANTHROPIC_API_KEY is set, calls go to Claude. Otherwise each agent
falls back to a deterministic heuristic defined in its own module.
"""
from __future__ import annotations

import os
from typing import Optional


def api_key_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def call_claude(system: str, user: str, max_tokens: int = 500) -> Optional[str]:
    """Return Claude's response text, or None if no API key / call fails."""
    if not api_key_available():
        return None
    try:
        import anthropic  # local import keeps the dep optional at install time
    except ImportError:
        return None

    try:
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=max_tokens,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text if resp.content else None
    except Exception as e:  # noqa: BLE001 - fall back to heuristic on any error
        print(f"[llm_client] API call failed, falling back to heuristic: {e}")
        return None
