"""Image-strip fallback interface; unresolved pairs are not assigned guessed motion."""

from typing import Any


def estimate_vertical_displacement(_previous: Any, _current: Any) -> None:
    # Reserved for a configured strip matcher. None explicitly means unresolved.
    return None
