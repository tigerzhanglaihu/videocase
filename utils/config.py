"""Platform profile loading."""

import json
from pathlib import Path
from typing import Any

PROFILE_PATH = Path(__file__).resolve().parents[1] / "config" / "video_profiles.json"

CHAT_IMAGE_MERGE_CONFIG = {
    "enabled": True,
    "batch_size": 10,
}


def load_profile(platform: str) -> dict[str, Any]:
    profiles = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    return profiles.get(platform.upper(), profiles["GENERIC"])
