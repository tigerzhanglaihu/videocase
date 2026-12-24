"""Tests for strict ordered secondary -> primary timestamp matching."""

from __future__ import annotations

import unittest

from utils.chat_message_fusion import match_secondary_timestamps


def _obs(
    role: str,
    record_id: int,
    message_index: int,
    sender: str,
    content: str,
    *,
    timestamp: str | None = None,
    time_source: str = "unknown",
    frame_index: int = 0,
    source_file: str = "",
) -> dict[str, object]:
    return {
        "observation_id": 0,
        "record_id": record_id,
        "message_index": message_index,
        "sequence_role": role,
        "source_file": source_file,
        "ocr_source_file": source_file,
        "frame_index": frame_index,
        "timestamp_seconds": float(frame_index) if frame_index else None,
        "direction": "up",
        "position": [0, float(message_index) * 50, 100, 40],
        "source_y": float(message_index) * 50,
        "segment_id": "primary" if role != "secondary" else None,
        "sender": sender,
        "content": content,
        "msg_type": "text",
        "confidence": 0.9,
        "timestamp_raw": timestamp,
        "timestamp": timestamp,
        "time_anchor": timestamp,
        "time_precision": "minute" if timestamp else "unknown",
        "time_source": time_source,
        "time_status": "UNKNOWN" if not timestamp else "RECOGNIZED",
        "conflicting_timestamps": [],
    }


_PRIMARY = "primary"
_SECONDARY = "secondary"


class SecondaryTimestampMatchingTests(unittest.TestCase):
    def test_t01_unique_sender_and_content_is_supplemented(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["timestamp"], "2025-09-28 10:20")
        self.assertEqual(messages[0]["time_status"], "RECOGNIZED")
        # primary source + one matched secondary source
        self.assertEqual(len(messages[0]["sources"]), 2)
        self.assertEqual(messages[0]["sources"][1]["sequence_role"], "secondary")

    def test_t02_same_unique_message_seen_in_multiple_frames_groups_together(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
            _obs(_SECONDARY, 11, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        self.assertEqual(messages[0]["timestamp"], "2025-09-28 10:20")
        # Both frame observations land on the same primary message.
        secondary_sources = [
            s for s in messages[0]["sources"] if s["sequence_role"] == "secondary"
        ]
        self.assertEqual(len(secondary_sources), 2)

    def test_t03_full_repeated_sequence_is_matched_in_order(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的"),
            _obs(_PRIMARY, 0, 1, "李四", "收到"),
            _obs(_PRIMARY, 0, 2, "张三", "好的"),
            _obs(_PRIMARY, 0, 3, "李四", "明天见"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:00", time_source="explicit"),
            _obs(_SECONDARY, 10, 1, "李四", "收到",
                 timestamp="2025-09-28 10:01", time_source="explicit"),
            _obs(_SECONDARY, 10, 2, "张三", "好的",
                 timestamp="2025-09-28 10:02", time_source="explicit"),
            _obs(_SECONDARY, 10, 3, "李四", "明天见",
                 timestamp="2025-09-28 10:03", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        self.assertEqual(
            [m["timestamp"] for m in messages],
            ["2025-09-28 10:00", "2025-09-28 10:01",
             "2025-09-28 10:02", "2025-09-28 10:03"],
        )

    def test_t04_repeated_primary_without_anchors_is_not_supplemented(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的"),
            _obs(_PRIMARY, 0, 1, "李四", "收到"),
            _obs(_PRIMARY, 0, 2, "张三", "好的"),
            _obs(_PRIMARY, 0, 3, "李四", "明天见"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:00", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        # The lone repeated "好的" cannot be located -> neither copy gets a time.
        self.assertIsNone(messages[0]["timestamp"])
        self.assertIsNone(messages[2]["timestamp"])
        self.assertEqual(messages[0]["time_status"], "UNKNOWN")

    def test_t04b_intro_case_three_frames_one_repeated_each_do_not_over_assign(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的"),
            _obs(_PRIMARY, 0, 1, "李四", "收到"),
            _obs(_PRIMARY, 0, 2, "张三", "好的"),
            _obs(_PRIMARY, 0, 3, "李四", "明天见"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
            _obs(_SECONDARY, 11, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
            _obs(_SECONDARY, 12, 0, "张三", "好的",
                 timestamp="2025-09-28 10:22", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        # No unique anchor in any frame -> all three stay unmatched.
        self.assertIsNone(messages[0]["timestamp"])
        self.assertIsNone(messages[2]["timestamp"])

    def test_t05_primary_time_agrees_with_secondary_is_kept(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        self.assertEqual(messages[0]["timestamp"], "2025-09-28 10:20")
        self.assertNotEqual(messages[0]["time_status"], "CONFLICT")
        self.assertEqual(messages[0]["conflicting_timestamps"], [])

    def test_t06_primary_time_conflict_keeps_primary_and_marks_conflict(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:21", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        self.assertEqual(messages[0]["timestamp"], "2025-09-28 10:20")
        self.assertEqual(messages[0]["time_status"], "CONFLICT")
        self.assertEqual(
            sorted(messages[0]["conflicting_timestamps"]),
            ["2025-09-28 10:20", "2025-09-28 10:21"],
        )

    def test_primary_order_is_never_reordered_by_secondary(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "第一"),
            _obs(_PRIMARY, 0, 1, "李四", "第二"),
            _obs(_PRIMARY, 0, 2, "张三", "第三"),
            _obs(_SECONDARY, 10, 0, "张三", "第三",
                 timestamp="2025-09-28 10:02", time_source="explicit"),
            _obs(_SECONDARY, 10, 1, "张三", "第一",
                 timestamp="2025-09-28 10:00", time_source="explicit"),
        ]
        messages = match_secondary_timestamps(observations)
        self.assertEqual([m["content"] for m in messages], ["第一", "第二", "第三"])
        self.assertEqual(messages[0]["timestamp"], "2025-09-28 10:00")
        self.assertEqual(messages[2]["timestamp"], "2025-09-28 10:02")
        self.assertIsNone(messages[1]["timestamp"])

    def test_input_observations_are_not_mutated(self) -> None:
        observations = [
            _obs(_PRIMARY, 0, 0, "张三", "好的"),
            _obs(_SECONDARY, 10, 0, "张三", "好的",
                 timestamp="2025-09-28 10:20", time_source="explicit"),
        ]
        snapshot = [dict(item) for item in observations]
        match_secondary_timestamps(observations)
        for original, after in zip(snapshot, observations):
            self.assertEqual(original, after)


if __name__ == "__main__":
    unittest.main()
