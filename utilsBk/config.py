"""Platform profile loading."""

from pathlib import Path
from typing import Any

import yaml

PROFILE_PATH = Path(__file__).resolve().parents[1] / "config" / "video_profiles.yaml"

CHAT_IMAGE_MERGE_CONFIG = {
    "enabled": True,
}


def load_profile(platform: str) -> dict[str, Any]:
    profiles = yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))
    if not isinstance(profiles, dict):
        raise ValueError(f"视频配置文件格式无效：{PROFILE_PATH.name}")
    generic_profile = profiles.get("GENERIC")
    if not isinstance(generic_profile, dict):
        raise ValueError("视频配置缺少有效的 GENERIC 配置")
    profile = profiles.get(platform.upper(), generic_profile)
    if not isinstance(profile, dict):
        raise ValueError(f"视频平台配置无效：{platform}")
    return profile
