"""F07 分级文本匹配与 F08 Weighted LCS 的场景测试。"""

from __future__ import annotations

import unittest

from utils.merge_chat_json import ChatJsonMerger

ZHANG = "张三"
LI = "李四"

A = "明天下午三点在会议室开会"
B = "收到，我会提前准备好材料"
C = "这个月的报表已经发给你了"
D = "好的我先看一下有问题再说"
E = "另外记得把投影仪报修一下"
F = "没问题我下午就联系维修师傅"
G = "维修好了记得在群里同步"


def record(name: str, pairs: list[tuple[str, str]]) -> dict:
    return {
        "source": {"file_name": name},
        "time_separators": [],
        "messages": [
            {"sender": sender, "content": content, "msg_type": "text",
             "position": [0, 100 + index * 60, 100, 40]}
            for index, (sender, content) in enumerate(pairs)
        ],
    }


def contents(result: dict) -> list[str]:
    return [message["content"] for message in result["messages"]]


class MatchMessageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.merger = ChatJsonMerger()
        self.merger._reset()

    def test_level1_exact(self) -> None:
        result = self.merger._match_message({"sender": ZHANG, "content": A},
                                           {"sender": ZHANG, "content": A})
        self.assertTrue(result["matched"])
        self.assertEqual(result["match_type"], "exact")
        self.assertEqual(result["weight"], 1.0)
        self.assertTrue(result["sender_matched"])
        self.assertTrue(result["side_matched"])
        self.assertTrue(result["content_matched"])
        self.assertFalse(result["timestamp_conflict"])

    def test_level2_normalized_punctuation(self) -> None:
        result = self.merger._match_message({"sender": ZHANG, "content": "你吃了吗？"},
                                           {"sender": ZHANG, "content": "你吃了吗"})
        self.assertTrue(result["matched"])
        self.assertEqual(result["match_type"], "normalized")
        self.assertEqual(result["weight"], 0.98)

    def test_level3_fuzzy_edit_distance(self) -> None:
        result = self.merger._match_message({"sender": ZHANG, "content": "你吃了吗"},
                                           {"sender": ZHANG, "content": "你你吃了吗"})
        self.assertTrue(result["matched"])
        self.assertEqual(result["match_type"], "fuzzy")
        self.assertAlmostEqual(result["similarity"], 0.8, places=2)

    def test_short_text_requires_exact(self) -> None:
        result = self.merger._match_message({"sender": ZHANG, "content": "好的"},
                                           {"sender": ZHANG, "content": "好吧"})
        self.assertFalse(result["matched"])
        self.assertEqual(result["match_type"], "none")

    def test_digit_conflict_blocks_fuzzy_merge(self) -> None:
        result = self.merger._match_message({"sender": ZHANG, "content": "转账1000元"},
                                           {"sender": ZHANG, "content": "转账100元"})
        self.assertFalse(result["matched"])

    def test_sender_and_type_must_match(self) -> None:
        self.assertFalse(self.merger._match_message(
            {"sender": ZHANG, "content": A}, {"sender": LI, "content": A})["matched"])
        self.assertFalse(self.merger._match_message(
            {"sender": ZHANG, "content": A, "msg_type": "text"},
            {"sender": ZHANG, "content": A, "msg_type": "image"})["matched"])

    def test_timestamp_is_not_a_hard_condition(self) -> None:
        result = self.merger._match_message(
            {"sender": ZHANG, "content": A, "timestamp": "2025-09-29 10:30"},
            {"sender": ZHANG, "content": A, "timestamp": "2025-09-29 10:31"},
        )
        self.assertTrue(result["matched"])
        self.assertTrue(result["timestamp_conflict"])


class MatchSequenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.merger = ChatJsonMerger()

    def test_middle_insert_and_tail_append(self) -> None:
        primary = record("long.jpg", [(ZHANG, A), (LI, B), (ZHANG, C), (LI, D), (ZHANG, F)])
        frame = record("frame.png", [(ZHANG, C), (LI, D), (ZHANG, E), (ZHANG, F), (ZHANG, G)])
        result = self.merger.merge([primary], [frame])
        self.assertEqual(contents(result), [A, B, C, D, E, F, G])
        self.assertEqual(result["summary"]["inserted_message_count"], 2)
        self.assertEqual(result["summary"]["matched_message_count"], 3)

    def test_repeated_short_message_matches_by_context(self) -> None:
        primary = record("long.jpg", [(ZHANG, A), (LI, "好的"), (ZHANG, B), (LI, C),
                                      (ZHANG, "好的"), (LI, D)])
        frame = record("frame.png", [(LI, C), (ZHANG, "好的"), (LI, D), (ZHANG, E)])
        result = self.merger.merge([primary], [frame])
        self.assertEqual(contents(result), [A, "好的", B, C, "好的", D, E])
        self.assertEqual(result["messages"][4]["sources"][-1]["file_name"], "frame.png")
        self.assertNotIn("frame.png", [
            source.get("file_name") for source in result["messages"][1].get("sources") or []
            if source.get("file_id")
        ])

    def test_fuzzy_message_between_exact_anchors(self) -> None:
        primary = record("long.jpg", [(ZHANG, A), (LI, "你吃了吗？"), (ZHANG, B), (LI, C)])
        frame = record("frame.png", [(ZHANG, A), (LI, "你你吃了吗"), (ZHANG, B), (LI, C), (ZHANG, D)])
        result = self.merger.merge([primary], [frame])
        self.assertEqual(result["messages"][1]["content"], "你吃了吗？")
        self.assertEqual(contents(result)[-1], D)
        self.assertEqual(result["summary"]["final_message_count"], 5)

    def test_single_short_anchor_is_not_confirmed(self) -> None:
        primary = record("long.jpg", [(ZHANG, "好的")])
        frame = record("frame.png", [(ZHANG, "好的")])
        result = self.merger.merge([primary], [frame])
        self.assertEqual(result["summary"]["matched_message_count"], 0)
        self.assertEqual(result["summary"]["final_message_count"], 1)

    def test_both_sides_have_messages_in_same_gap_is_not_inserted(self) -> None:
        X = "长图这里有一条截图没有的消息"
        Y = "截图这里有一条长图没有的消息"
        primary = record("long.jpg", [(ZHANG, A), (LI, B), (ZHANG, X), (LI, D), (ZHANG, F)])
        frame = record("frame.png", [(LI, B), (ZHANG, Y), (LI, D), (ZHANG, F)])
        result = self.merger.merge([primary], [frame])
        self.assertEqual(contents(result), [A, B, X, D, F])
        self.assertNotIn(Y, contents(result))

    def test_head_extension_when_first_anchor_is_head(self) -> None:
        H = "这条消息只出现在截图的最上面"
        primary = record("long.jpg", [(ZHANG, A), (LI, B)])
        frame = record("frame.png", [(LI, H), (ZHANG, A), (LI, B)])
        result = self.merger.merge([primary], [frame])
        self.assertEqual(contents(result), [H, A, B])

    def test_sequence_output_schema(self) -> None:
        primary = record("long.jpg", [(ZHANG, A), (LI, B), (ZHANG, C)])
        frame = record("frame.png", [(ZHANG, A), (LI, B), (ZHANG, C)])
        merger = ChatJsonMerger()
        merger._reset()
        merger._normalize_records([primary], False)
        records = merger._normalize_records([primary], False)
        frames = merger._normalize_records([frame], False)
        merger._confirmed_pairs = merger._collect_confirmed_pairs(frames)
        messages = merger._build_primary_sequence(records, False)
        merger._frame_record_id = 0
        result = merger._match_sequence(messages, frames[0]["messages"], False)
        for key in ("matched", "matched_pairs", "insertions", "unmatched_indices",
                    "ambiguous_indices", "ambiguous", "match_weight"):
            self.assertIn(key, result)
        self.assertTrue(result["matched"])
        self.assertEqual(len(result["matched_pairs"]), 3)


if __name__ == "__main__":
    unittest.main()
