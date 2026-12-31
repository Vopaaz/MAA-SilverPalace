import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from maa.define import MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum

from scripts.hotel_lab.capture import HotelReader, capture_game, connect_reader
from scripts.hotel_lab.dataset import FrameFilter, Recording, SampleLimitReached, Scene, identify_objective, identify_scene
from scripts.hotel_lab.review import read_annotations, read_rows, validate_box, write_candidates


def game_image(level=60):
    return np.full((720, 1280, 3), level, np.uint8)


class HotelCaptureTest(unittest.TestCase):
    @patch("scripts.hotel_lab.capture.Win32Controller")
    def test_connect_read_only_to_the_verified_game(self, controller):
        window = Mock(handle=431)
        controller.return_value.info = {"hwnd": 431}
        connect_reader(window)
        window.check.assert_called_once()
        controller.assert_called_once_with(431, MaaWin32ScreencapMethodEnum.FramePool,
                                           MaaWin32InputMethodEnum.Null, MaaWin32InputMethodEnum.Null)
        controller.return_value.set_screenshot_target_short_side.assert_called_once_with(720)
        controller.return_value.info = {"hwnd": 432}
        with self.assertRaisesRegex(RuntimeError, "目标"):
            connect_reader(window)

    @patch("scripts.hotel_lab.capture.win32gui.IsIconic", return_value=False)
    @patch("scripts.hotel_lab.capture.win32gui.GetForegroundWindow")
    def test_background_wrong_size_and_switch_during_capture_are_discarded(self, foreground, minimized):
        window = Mock(handle=431)
        controller = Mock()
        foreground.side_effect = [432, 431, 431, 432]
        window.client_size.return_value = (3440, 1440)
        self.assertIsNone(capture_game(window, controller))
        self.assertIsNone(capture_game(window, controller))
        controller.post_screencap.assert_not_called()
        window.client_size.return_value = (1920, 1080)
        self.assertIsNone(capture_game(window, controller))
        controller.post_screencap.return_value.wait.return_value.get.assert_not_called()

    @patch("scripts.hotel_lab.capture.is_active", return_value=True)
    def test_rejects_an_unscaled_frame(self, active):
        controller = Mock()
        controller.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((1080, 1920, 3))
        with self.assertRaisesRegex(RuntimeError, "尺寸"):
            capture_game(Mock(), controller)

    def test_only_door_and_checkout_objectives_inside_the_hotel_are_saved(self):
        self.assertEqual(identify_objective("选择扇门进入下房间"), "door")
        self.assertEqual(identify_objective("交后结算本"), "checkout")
        for objective in ("击败所有敌人", "获得催化剂", "与目标交互后开启战斗", "等待至夜晚20：00"):
            self.assertIsNone(identify_objective(objective))
        self.assertIsNone(identify_scene("等待至夜晚", "1/12", "door"))
        self.assertEqual(identify_scene("辉煌岁层级难度IV", "11/1", "door"), Scene("辉煌岁月", 11, "door"))
        self.assertEqual(identify_scene("窃语与秘辛层级", "", "checkout"), Scene("窃语与秘辛", None, "checkout"))

    def test_reader_skips_unrelated_screen_without_further_ocr(self):
        reader = object.__new__(HotelReader)
        reader.tasker = Mock()
        reader.read_line = Mock(side_effect=["战斗", "选择一扇门进入下一房间", "摩登时代层级难度Ⅱ", "2/12"])
        frame = game_image()
        self.assertIsNone(reader.read_scene(frame))
        self.assertEqual(reader.read_line.call_count, 1)
        self.assertEqual(reader.read_scene(frame), Scene("摩登时代", 2, "door"))
        self.assertEqual(reader.tasker.clear_cache.call_count, 2)


class HotelDatasetTest(unittest.TestCase):
    def test_review_keeps_unverified_candidates_separate_from_labels_and_skips_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            rows = [dict(file="01.jpg", objective="door"), dict(file="02.jpg", objective="checkout"),
                    dict(file="03.jpg", objective="door")]
            label = dict(file="01.jpg", status="draft", group="one", doors=[])
            path = output / "annotations.jsonl"
            path.write_text(json.dumps(label), "utf8")
            labels = read_annotations(output, {"01.jpg"})
            with patch("scripts.hotel_lab.review.propose_sills", return_value=[]) as propose:
                write_candidates(output, rows, labels)
            propose.assert_called_once_with(output / "03.jpg")
            self.assertEqual(read_rows(path), [label])
            self.assertEqual(read_rows(output / "candidates.jsonl"), [dict(file="03.jpg", candidates=[])])
            with self.assertRaises(ValueError):
                read_annotations(output, {"02.jpg"})

    def test_boxes_use_recognition_coordinates(self):
        self.assertTrue(validate_box([0, 0, 1280, 720]))
        for box in ([40, 90, 40, 121], [-1, 5, 0, 50], [1, 2, 1600, 910], [33, 44, 55, 11]):
            self.assertFalse(validate_box(box))

    def test_small_brightness_changes_and_repeated_angles_are_filtered(self):
        selector = FrameFilter()
        self.assertTrue(selector.accept(game_image()))
        self.assertFalse(selector.accept(game_image(61)))
        self.assertTrue(selector.accept(game_image(96)))
        self.assertFalse(selector.accept(game_image()))

    @patch("scripts.hotel_lab.dataset.encode_sample", return_value=b"frame")
    def test_records_immediately_and_resets_duplicates_after_room_or_time_gap(self, encode):
        first = Scene("摩登时代", 2, "door")
        second = Scene("摩登时代", 3, "door")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "session"
            recording = Recording(output)
            frame = game_image()
            self.assertTrue(recording.record(frame, first, 100))
            self.assertFalse(recording.record(frame, first, 350))
            self.assertTrue(recording.record(frame, second, 600))
            self.assertTrue(recording.record(frame, second, 10000))
            rows = [json.loads(line) for line in (output / "frames.jsonl").read_text("utf8").splitlines()]
            self.assertEqual([row["segment"] for row in rows], [1, 2, 3])
            self.assertEqual([row["time_ms"] for row in rows], [100, 600, 10000])
            self.assertTrue(all((output / row["file"]).read_bytes() == b"frame" for row in rows))
            self.assertEqual(encode.call_count, 3)
            with self.assertRaises(FileExistsError):
                Recording(output)

    @patch("scripts.hotel_lab.dataset.encode_sample", return_value=b"frame")
    def test_limits_do_not_write_partial_samples(self, encode):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "session"
            recording = Recording(output)
            with patch("scripts.hotel_lab.dataset.MAX_BYTES", 4), self.assertRaises(SampleLimitReached):
                recording.record(game_image(), Scene("摩登时代", 2, "door"), 100)
            with patch("scripts.hotel_lab.dataset.shutil.disk_usage", return_value=Mock(free=0)):
                with self.assertRaises(SampleLimitReached):
                    recording.record(game_image(90), Scene("摩登时代", 2, "door"), 200)
            self.assertEqual(list(output.iterdir()), [])
