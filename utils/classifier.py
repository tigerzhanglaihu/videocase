"""Three-frame video classifier with an OCR-based CHAT gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Classification:
    type: str
    platform: str
    confidence: float
    reason: str = ""
    source: str = "vision"
    chat_top_ratio: float | None = None
    search_bottom_ratio: float | None = None
    chat_bottom_margin_ratio: float | None = None
    recipient: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


VisionClassifier = Callable[[Any], Classification]
_vision_classifier: VisionClassifier | None = None


def register_vision_classifier(classifier: VisionClassifier) -> None:
    """Register an optional image model for non-chat categories and platform hints."""
    global _vision_classifier
    _vision_classifier = classifier


def classify_video_frames(frames: list[tuple[int, float, Any]], min_confidence: float = 0.75
                          ) -> tuple[Classification, dict[int, dict[str, Any]]]:
    """OCR preflight frames until a strict-majority CHAT decision is reached."""
    from utils.chat_recognition import observe_chat_frame_visual, recognize_chat_frame
    from utils.ocr_frame import is_chat_observation

    observations: dict[int, dict[str, Any]] = {}
    chat_observations: list[dict[str, Any]] = []
    required_chat_frames = len(frames) // 2 + 1

    for frame_index, timestamp, frame in frames:
        visual_observation = observe_chat_frame_visual(frame, frame_index, timestamp)
        if is_chat_observation(visual_observation, frame.shape):
            observation = recognize_chat_frame(frame, frame_index, timestamp)
            observations[frame_index] = observation
            chat_observations.append(observation)
        else:
            observations[frame_index] = visual_observation
        if len(chat_observations) >= required_chat_frames:
            confidence = max(float(message.get("confidence") or 0.0)
                             for obs in chat_observations for message in obs["messages"])
            platform, source = "GENERIC", "chat_ocr"
            if _vision_classifier:
                for classified_index, _, classified_frame in frames:
                    if classified_index not in observations:
                        continue
                    try:
                        prediction = _vision_classifier(classified_frame)
                    except Exception:
                        continue
                    if prediction.type.upper() == "CHAT" and prediction.confidence >= min_confidence:
                        if prediction.platform.upper() not in {"", "UNKNOWN"}:
                            platform, source = prediction.platform.upper(), "chat_ocr+vision"
                            break
            return Classification(
                "CHAT", platform, confidence,
                f"Chat content detected in {len(chat_observations)} of {len(frames)} middle frames.", source,
            ), observations

        remaining_frames = len(frames) - len(observations)
        if len(chat_observations) + remaining_frames < required_chat_frames:
            break

    if _vision_classifier is None:
        return Classification("UNKNOWN", "UNKNOWN", 0.0,
                              "No chat content was detected and no visual classifier is configured."), observations

    predictions: list[Classification] = []
    for _, _, frame in frames:
        try:
            prediction = _vision_classifier(frame)
        except Exception:
            continue
        kind = prediction.type.upper()
        if kind in {"DOCUMENT", "WEB", "OTHER"} and prediction.confidence >= min_confidence:
            predictions.append(Classification(kind, prediction.platform.upper(), prediction.confidence,
                                              prediction.reason, prediction.source))
    if not predictions:
        return Classification("UNKNOWN", "UNKNOWN", 0.0,
                              "Middle-frame visual classification was unavailable or below threshold."), observations

    groups: dict[str, list[Classification]] = {}
    for prediction in predictions:
        groups.setdefault(prediction.type, []).append(prediction)
    winner = max(groups.values(), key=lambda group: (len(group), sum(item.confidence for item in group)))
    return max(winner, key=lambda item: item.confidence), observations
