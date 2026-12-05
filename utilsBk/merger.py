"""Compatibility façade for cross-frame conversation reconstruction."""

from typing import Any

from utils.conversation_reconstructor import reconstruct_conversation


def merge_observations(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the canonical conversation while preserving source-frame provenance."""
    conversation, _ = reconstruct_conversation(observations)
    return conversation
