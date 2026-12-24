"""Regression tests for cropping chat screenshots once, before keyframe selection."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from utils.chat_frame import read_image, save_image
from utils.image_dedup import filter_similar_images
from utils.merge_long_image import merge_chat_images
from utils.ocr_frame import ocr_frame
from utils.updown_check import calculate_chat_ui_bounds, crop_chat_frames


class ChatFrameCropTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "有效帧"
        self.src.mkdir()
        self.frame = np.zeros((400, 240, 3), dtype=np.uint8)
        self.frame[40:360] = 210
        self.first = self.src / "frame_10_0.100s.png"
        self.second = self.src / "frame_2_0.200s.png"

    def test_time_order_and_one_boundary_for_all_frames(self):
        other = self.frame.copy()
        other[39:40] = 210
        other[356:360] = 0
        save_image(other, self.second)
        save_image(self.frame, self.first)
        with patch("utils.updown_check.calculate_chat_ui_bounds",
                   wraps=calculate_chat_ui_bounds) as detect:
            result = crop_chat_frames(self.src, debug_flag=True)
        self.assertEqual(detect.call_count, 1)
        self.assertEqual(result["reference_frame"], self.first.name)
        target = Path(result["output_dir"])
        self.assertEqual(result["cropped_count"], 2)
        self.assertTrue((target / "debug" / "bounds.png").exists())
        for path, image in [(self.first, self.frame), (self.second, other)]:
            np.testing.assert_array_equal(read_image(path), image)
            np.testing.assert_array_equal(read_image(target / path.name), image[40:360])
        with self.assertRaises(FileExistsError):
            crop_chat_frames(self.src)

    def test_boundary_failure_retries_next_frame_without_losing_first(self):
        for path in (self.first, self.second):
            save_image(self.frame, path)
        with patch("utils.updown_check.calculate_chat_ui_bounds",
                   side_effect=[ValueError("invalid"), calculate_chat_ui_bounds(self.frame)]):
            result = crop_chat_frames(self.src)
        self.assertEqual(result["reference_frame"], self.second.name)
        self.assertEqual(result["cropped_count"], 2)

    def test_no_valid_input_and_size_change(self):
        with self.assertRaises(NotADirectoryError):
            crop_chat_frames(self.root / "missing")
        with self.assertRaises(ValueError):
            crop_chat_frames(self.src)
        save_image(self.frame, self.first)
        save_image(self.frame[:-1], self.second)
        with self.assertRaisesRegex(ValueError, "尺寸不一致"):
            crop_chat_frames(self.src)
        self.assertEqual(list((self.root / "frames_cropped").iterdir()), [])

    def test_original_offsets_and_no_recipient_ocr_on_content(self):
        save_image(self.frame, self.first)
        with patch("utils.updown_check.calculate_chat_ui_bounds") as detect:
            result = crop_chat_frames(self.src, margin_ratios=(0.09, 0.1))
            detect.assert_not_called()
        body = Path(result["output_dir"]) / self.first.name
        with patch("utils.ocr_frame.calculate_chat_ui_bounds") as detect, patch(
            "utils.ocr_frame.parse_chat_content",
            return_value={"source": {}, "messages": [{"position": [2, 8, 5, 6]}],
                          "time_separators": [{"position": [1, 3, 6, 4]}]},
        ) as parse:
            record = ocr_frame(body, crop_bounds=result["bounds"])
            detect.assert_not_called()
            np.testing.assert_array_equal(parse.call_args.args[0], self.frame[36:360])
        self.assertEqual(record["messages"][0]["position"][1], 44)
        self.assertEqual(record["time_separators"][0]["position"][1], 39)
        self.assertEqual(record["source"]["height"], 400)
        merged = merge_chat_images(body.parent, "auto", self.root / "long",
                                   top_margin_ratio=0, bottom_margin_ratio=0,
                                   source_y_offset=36)
        mapping = merged["source_mappings"][0]["sources"][0]
        self.assertEqual((mapping["y_start"], mapping["y_end"]), (0, 324))
        self.assertEqual((mapping["source_y_start"], mapping["source_y_end"]), (36, 360))

    def test_blurry_frame_never_becomes_hash_baseline(self):
        for path in (self.first, self.second):
            save_image(self.frame, path)
        dest = self.root / "filtered"
        filter_similar_images(self.src, dest, excluded_names={self.first.name})
        self.assertEqual(list(dest.iterdir()), [dest / self.second.name])


if __name__ == "__main__":
    unittest.main()
