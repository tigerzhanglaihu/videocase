"""WeChat-specific normalization for fixed system message text."""

from __future__ import annotations

import re


_FIXED_MESSAGE_RULES = (
    (
        re.compile(r"you\s*recalled\s*a\s*message[.!。]?", re.IGNORECASE),
        "You recalled a message",
    ),
    (
        re.compile(r"你\s*撤回\s*了\s*一\s*条\s*消息[。.!]?"),
        "你撤回了一条消息",
    ),
    (
        re.compile(r"对方\s*撤回\s*了\s*一\s*条\s*消息[。.!]?"),
        "对方撤回了一条消息",
    ),
)


def normalize_wechat_fixed_message(text: str) -> str:
    """Canonicalize known WeChat system phrases without changing chat text."""
    candidate = text.strip()
    for pattern, canonical_text in _FIXED_MESSAGE_RULES:
        if pattern.fullmatch(candidate):
            return canonical_text
    return text


def is_wechat_fixed_message(text: str) -> bool:
    """Return whether OCR text is one of the configured fixed WeChat notices."""
    candidate = text.strip()
    return any(pattern.fullmatch(candidate) for pattern, _ in _FIXED_MESSAGE_RULES)
