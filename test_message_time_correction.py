"""Unit tests for explicit chat-time separator association."""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from datetime import date
from io import StringIO

from utils.message_time_correction import correct_message_timestamps


def _event(event_type: str, screenshot_id: str, **fields: object) -> dict[str, object]:
    return {"type": event_type, "screenshot_id": screenshot_id, **fields}


class CorrectMessageTimestampsTests(unittest.TestCase):
    def test_t01_full_date_anchor_is_normalized_and_inherited(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="Nov 10, 2025 20:10"),
            _event("message", "shot-1", sender="我", content="第一条"),
            _event("message", "shot-1", sender="对方", content="第二条"),
        ])
        self.assertEqual(result[0]["timestamp"], "2025-11-10 20:10")
        self.assertEqual(result[0]["time_source"], "explicit")
        self.assertEqual(result[1]["timestamp"], "2025-11-10 20:10")
        self.assertEqual(result[1]["time_source"], "inherited")

    def test_t02_month_day_anchor_uses_reference_year(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="9/28 16:04"),
            _event("message", "shot-1", content="消息"),
        ], reference_date=date(2025, 11, 10))
        self.assertEqual(result[0]["timestamp"], "2025-09-28 16:04")
        self.assertEqual(result[0]["time_anchor"], "9/28 16:04")
        self.assertEqual(result[0]["time_precision"], "minute")

    def test_ocr_compacted_separator_text_is_supported(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="Nov9,202520:39"),
            _event("message", "shot-1", content="有年份"),
            _event("time", "shot-1", text="9/2816:04"),
            _event("message", "shot-1", content="无年份"),
        ], reference_date=date(2025, 11, 10))
        self.assertEqual(result[0]["timestamp"], "2025-11-09 20:39")
        self.assertEqual(result[1]["timestamp"], "2025-09-28 16:04")
        self.assertEqual(result[1]["time_anchor"], "9/2816:04")

    def test_t03_multiple_messages_inherit_same_anchor(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="9月28日 16:04"),
            _event("message", "shot-1", content="A"),
            _event("message", "shot-1", content="B"),
            _event("message", "shot-1", content="C"),
        ], reference_date=date(2025, 11, 10))
        self.assertEqual([item["timestamp"] for item in result], ["2025-09-28 16:04"] * 3)
        self.assertEqual([item["time_anchor"] for item in result], ["9月28日 16:04"] * 3)
        self.assertEqual([item["time_source"] for item in result], ["explicit", "inherited", "inherited"])

    def test_t04_new_anchor_replaces_previous_anchor(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="9/28 16:04"),
            _event("message", "shot-1", content="A"),
            _event("time", "shot-1", text="9/28 16:06"),
            _event("message", "shot-1", content="B"),
        ], reference_date=date(2025, 11, 10))
        self.assertEqual(result[0]["time_anchor"], "9/28 16:04")
        self.assertEqual(result[0]["timestamp"], "2025-09-28 16:04")
        self.assertEqual(result[1]["time_anchor"], "9/28 16:06")
        self.assertEqual(result[1]["timestamp"], "2025-09-28 16:06")
        self.assertEqual(result[1]["time_source"], "explicit")

    def test_t05_no_anchor_does_not_parse_message_text_or_raw_time(self) -> None:
        result = correct_message_timestamps([
            _event("message", "shot-1", content="Nov 10, 2025 20:10", timestamp_raw="20:10"),
        ])
        self.assertIsNone(result[0]["timestamp"])
        self.assertEqual(result[0]["timestamp_raw"], "20:10")
        self.assertIsNone(result[0]["time_anchor"])
        self.assertEqual(result[0]["time_source"], "unknown")

    def test_t06_screenshot_boundary_resets_anchor(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="9/28 16:04"),
            _event("message", "shot-1", content="上一张图"),
            _event("message", "shot-2", content="新截图无锚点"),
        ])
        self.assertEqual(result[0]["time_anchor"], "9/28 16:04")
        self.assertIsNone(result[1]["timestamp"])
        self.assertIsNone(result[1]["time_anchor"])

    def test_t07_anchor_only_affects_following_messages(self) -> None:
        result = correct_message_timestamps([
            _event("message", "shot-1", content="锚点之前"),
            _event("time", "shot-1", text="2025-11-10 20:10"),
            _event("message", "shot-1", content="锚点之后"),
        ])
        self.assertIsNone(result[0]["timestamp"])
        self.assertEqual(result[1]["timestamp"], "2025-11-10 20:10")

    def test_t08_fills_reference_date_without_adding_seconds(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="20:10"),
            _event("message", "shot-1", content="消息", timestamp_raw="20:10"),
        ], reference_date=date(2025, 11, 10))
        self.assertEqual(result[0]["timestamp_raw"], "20:10")
        self.assertEqual(result[0]["timestamp"], "2025-11-10 20:10")
        self.assertEqual(result[0]["time_anchor"], "20:10")

    def test_t09_same_anchor_does_not_create_per_message_seconds(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="Nov 10, 2025 20:10"),
            _event("message", "shot-1", content="A"),
            _event("message", "shot-1", content="B"),
        ])
        self.assertEqual([item["timestamp"] for item in result], ["2025-11-10 20:10"] * 2)
        self.assertTrue(all(":00" not in item["timestamp"] for item in result))

    def test_relative_anchors_use_reference_date(self) -> None:
        for anchor in ("今天 20:10", "昨天 20:10", "Today 20:10", "Yesterday 20:10"):
            with self.subTest(anchor=anchor):
                result = correct_message_timestamps([
                    _event("time", "shot-1", text=anchor),
                    _event("message", "shot-1", content="消息"),
                ], reference_date=date(2025, 11, 10))
                expected_date = "2025-11-09" if anchor.lower().startswith(("昨天", "yesterday")) else "2025-11-10"
                self.assertEqual(result[0]["timestamp"], f"{expected_date} 20:10")
                self.assertEqual(result[0]["time_anchor"], anchor)
                self.assertEqual(result[0]["time_precision"], "minute")

    def test_invalid_separator_does_not_clear_prior_anchor(self) -> None:
        result = correct_message_timestamps([
            _event("time", "shot-1", text="9/28 16:04"),
            _event("message", "shot-1", content="A"),
            _event("time", "shot-1", text="2025年2月30日 20:10"),
            _event("message", "shot-1", content="B"),
        ], reference_date=date(2025, 11, 10))
        self.assertEqual(result[1]["time_anchor"], "9/28 16:04")
        self.assertEqual(result[1]["timestamp"], "2025-09-28 16:04")
        self.assertEqual(result[1]["time_source"], "inherited")

    def test_input_records_are_not_mutated_and_message_order_is_preserved(self) -> None:
        events = [
            _event("time", "shot-1", text="9/28 16:04"),
            _event("message", "shot-1", sender="我", content="第一条"),
            _event("message", "shot-1", sender="对方", content="第二条"),
        ]
        result = correct_message_timestamps(events)
        self.assertEqual([item["content"] for item in result], ["第一条", "第二条"])
        self.assertEqual([item["sender"] for item in result], ["我", "对方"])
        self.assertNotIn("timestamp", events[1])

    def test_debug_is_silent_by_default(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            correct_message_timestamps([
                _event("time", "shot-1", text="9/28 16:04"),
                _event("message", "shot-1", content="消息"),
            ], reference_date=date(2025, 11, 10))
        self.assertEqual(output.getvalue(), "")

    def test_debug_logs_screenshot_boundary_and_message_time(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            correct_message_timestamps([
                _event("time", "shot-1", text="9/28 16:04"),
                _event("message", "shot-1", content="第一张"),
                _event("message", "shot-2", content="第二张"),
            ], reference_date=date(2025, 11, 10), debug=True)
        self.assertIn("[TIME BOUNDARY]", output.getvalue())
        self.assertIn("reset_prev_anchor='9/28 16:04'", output.getvalue())
        self.assertIn("source='unknown'", output.getvalue())

if __name__ == "__main__":
    unittest.main()
