"""Shared ordering for frame files named with a frame index and video time."""

from __future__ import annotations

import math
import re
from pathlib import Path


_FRAME_INDEX_RE = re.compile(r"(?:^|_)frame[_-]?(\d+)(?=_|\.|$)", re.IGNORECASE)
_FRAME_TIME_RE = re.compile(r"_(\d+(?:\.\d+)?)s(?=\.[^.]+$)", re.IGNORECASE)


def _natural_name_key(name: str) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", name)
    )


def frame_file_sort_key(path: str | Path) -> tuple:
    """Sort by global video time. Backfill indices restart in each decoded interval.

    Names without a parseable frame index use natural filename order.
    Supports both padded and unpadded names, such as
    ``frame_00000009_0002.000s.jpg`` and ``frame_9_2.000s.png``.
    """
    path = Path(path)
    name = path.name
    frame_match = _FRAME_INDEX_RE.search(path.stem)
    if frame_match is None:
        return (1, _natural_name_key(name))

    time_match = _FRAME_TIME_RE.search(name)
    timestamp = float(time_match.group(1)) if time_match else math.inf
    return (0, timestamp, int(frame_match.group(1)), _natural_name_key(name))
