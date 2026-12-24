"""双向筛帧回归测试，输入为已裁剪正文。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from utils import filter_chat_keyframes as selector
from utils.chat_frame import read_image, save_image


class DirectionalKeyframesTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "frames_deduplicated"
        self.src.mkdir()

    def frames(self, positions):
        # 序号与时间顺序相反，确保两路都按录屏时间扫描。
        self.names = []
        for i, pos in enumerate(positions):
            image = np.full((400, 240, 3), 215, dtype=np.uint8)
            if pos is not None:
                for y, seed in (pos if isinstance(pos, list) else [(pos, 0)]):
                    image[y:y+40, 90:195] = (90, 225, 90)
                    ink = np.random.default_rng(seed).integers(0, 2, (30, 95), dtype=np.uint8)
                    image[y+5:y+35, 95:190] = ink[:, :, None] * 210
            name = f"frame_{100-i}_{i}.000s.png"
            self.names.append(name)
            save_image(image, self.src / name)

    def select(self, direction, **options):
        dest = self.root / f"{direction}_{len(list(self.root.iterdir()))}"
        selected = selector.filter_chat_keyframes_bidirectional(
            self.src, dest, scroll_type=direction, **options,
        )
        return [self.names.index(item.name) for item in selected]

    def test_down_tracks_top_bubble_in_time_order(self):
        self.frames([[(20, 0), (310, 1)], [(120, 0), (300, 2)], 220, 160])
        self.assertEqual(self.select("down"), [0, 2, 3])

    def test_up_tracks_bottom_bubble_without_fixed_edge_gate(self):
        self.frames([[(20, 1), (320, 0)], [(80, 2), (240, 0)], 160, 205])
        self.assertEqual(self.select("up"), [0, 2, 3])

    def test_repeated_opposite_movement_keeps_each_frame(self):
        self.frames([60, 120, 180, 240])
        self.assertEqual(self.select("up"), [0, 1, 2, 3])
        self.assertEqual(self.select("down"), [0, 3])

    def test_failed_match_flushes_candidate_and_keeps_current(self):
        self.frames([320, 230, 150, [(260, 2)], [(180, 3)], 110])
        with self.assertLogs(selector.logger, level="DEBUG") as logs:
            self.assertEqual(self.select("up", debug=True), [0, 2, 3, 4, 5])
        self.assertEqual(sum("decision=match_failed" in line for line in logs.output), 3)

    def test_missing_bubble_preserves_frame_and_restarts(self):
        self.frames([None, 310, 210, None, None, 180, None])
        for direction in ("up", "down"):
            self.assertEqual(self.select(direction), list(range(7)))

    def test_tolerance_and_end_flush(self):
        self.frames([320, 220, 215, 218])
        self.assertEqual(self.select("up"), [0, 1, 3])

    def test_static_single_and_empty(self):
        self.assertEqual(self.select("down"), [])
        self.frames([240])
        self.assertEqual(self.select("up"), [0])
        self.frames([240, 240, 240])
        self.assertEqual(self.select("down"), [0, 2])

    def test_debug_has_no_effect_on_selection_or_order(self):
        self.frames([40, 110, 220, 310])
        for direction, label in [("up", "forward"), ("down", "reverse")]:
            expected = self.select(direction)
            debug = self.root / label
            with patch.object(selector, "read_image", wraps=read_image) as reader:
                self.assertEqual(self.select(direction, debug=True, debug_dir=debug), expected)
            self.assertEqual([c.args[0].name for c in reader.call_args_list], self.names)
            self.assertEqual(sorted(p.name for p in debug.glob("*.png")),
                             sorted(f"{label}_{name}" for name in self.names[1:]))
            self.assertEqual(read_image(debug / f"{label}_{self.names[1]}").shape[:2], (400, 480))
        self.assertFalse(list(self.root.glob("*/annotated")))


if __name__ == "__main__":
    unittest.main()
