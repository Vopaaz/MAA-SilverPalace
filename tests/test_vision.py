import unittest
from unittest.mock import Mock

import numpy as np
from maa.context import Context
from maa.define import OCRResult, Rect

from silverpalace.vision import CaptureError, Screen, find_text
from silverpalace.windows import Window


class ScreenBindingTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window, handle=123)
        self.window.binding_selector.return_value = {"class_regex": "^UnrealWindow$", "window_regex": "^SilverPalace  $"}
        self.context = Mock(spec=Context)
        self.controller = self.context.tasker.controller
        self.controller.info = {"hwnd": 123}

    def test_launcher_button_requires_visible_foreground_target(self):
        screen = Screen(self.window, self.context)
        image = np.zeros((720, 1300, 3), dtype=np.uint8)
        screen.capture = Mock(return_value=image)
        screen.read = Mock(return_value=[OCRResult(Rect(1000, 520, 100, 50), 0.99, "开始游戏")])
        self.window.client_size.return_value = (1950, 1080)
        self.window.focus_game.return_value = False
        self.assertIsNone(screen.find_launch_button())
        screen.capture.assert_not_called()
        self.window.focus_game.return_value = True
        self.window.visible_point.return_value = None
        self.assertIsNone(screen.find_launch_button())
        self.window.visible_point.assert_called_once_with((1050, 545), (1300, 720), (1950, 1080))
        self.window.visible_point.return_value = (1600, 800)
        self.assertEqual(screen.find_launch_button(), (1050, 545))

    def test_combat_inputs_only_target_the_connected_window(self):
        screen = Screen(self.window, self.context)
        screen.set_attack_pressed(True)
        screen.set_attack_pressed(False)
        self.controller.post_touch_down.assert_called_once_with(640, 360)
        self.controller.post_touch_up.assert_called_once_with()
        self.controller.info = {"hwnd": 456}
        with self.assertRaises(RuntimeError):
            screen.set_key_pressed(ord("W"), True)
        self.controller.post_key_down.assert_not_called()

    def test_refuses_unbound_controller(self):
        self.context.run_action_direct.return_value.success = False
        with self.assertRaises(CaptureError):
            Screen(self.window, self.context)
        self.controller.post_click.assert_not_called()

    def test_refuses_another_window_even_if_binding_succeeded(self):
        self.controller.info = {"hwnd": 99}
        with self.assertRaises(RuntimeError):
            Screen(self.window, self.context)
        self.controller.post_screencap.assert_not_called()

    def test_rechecks_the_bound_handle_before_each_capture_and_click(self):
        screen = Screen(self.window, self.context)
        self.controller.info = {"hwnd": 456}
        with self.assertRaises(RuntimeError):
            screen.capture()
        with self.assertRaises(RuntimeError):
            screen.click((640, 506))
        self.controller.post_screencap.assert_not_called()
        self.controller.post_click.assert_not_called()

    def test_click_failure_is_reported(self):
        screen = Screen(self.window, self.context)
        self.controller.post_click.return_value.wait.return_value.succeeded = False
        with self.assertRaises(RuntimeError):
            screen.click((640, 506))
        self.controller.post_click.assert_called_once_with(640, 506)

    def test_turn_uses_relative_horizontal_input_on_bound_game_only(self):
        screen = Screen(self.window, self.context)
        screen.turn_camera(-125)
        self.controller.post_relative_move.assert_called_once_with(-125, 0)
        self.controller.post_relative_move.return_value.wait.return_value.succeeded = False
        with self.assertRaisesRegex(RuntimeError, "转动"):
            screen.turn_camera(110)
        self.controller.info = {"hwnd": 456}
        with self.assertRaises(RuntimeError):
            screen.turn_camera(110)
        self.assertEqual(self.controller.post_relative_move.call_count, 2)

    def test_escape_requires_valid_window_and_successful_keypress(self):
        screen = Screen(self.window, self.context)
        self.controller.post_click_key.return_value.wait.return_value.succeeded = False
        with self.assertRaises(RuntimeError):
            screen.press_escape()
        self.controller.info = {"hwnd": 456}
        with self.assertRaises(RuntimeError):
            screen.press_escape()
        self.controller.post_click_key.assert_called_once_with(0x1B)

    def test_to_do_list_uses_f2_only_on_the_verified_window(self):
        screen = Screen(self.window, self.context)
        screen.open_to_do_list()
        self.controller.info = {"hwnd": 456}
        with self.assertRaises(RuntimeError):
            screen.open_to_do_list()
        self.controller.post_click_key.assert_called_once_with(0x71)


def result(text: str, score: float = 0.99) -> OCRResult:
    return OCRResult(Rect(480, 481, 320, 50), score, text)


class RecognitionTest(unittest.TestCase):
    def setUp(self):
        self.screen = Mock(spec=Screen)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)

    def test_title_requires_matching_exit_control(self):
        self.screen.read.side_effect = [[result("CLICK TO START")], []]
        self.assertIsNone(Screen.find_start_button(self.screen, self.image))

    def test_keyboard_and_controller_prompts(self):
        for text in ("CLICKTO START", "CLICK TO START", "APRESSTOSTART", "PRESS TO START"):
            with self.subTest(text=text):
                title_reads = 2 if "PRESS" in text else 1
                self.screen.read.side_effect = [[result(text)]] * title_reads + [[result("退出")]]
                self.assertEqual(Screen.find_start_button(self.screen, self.image), (640, 506))

    def test_unrelated_or_uncertain_results_are_not_actionable(self):
        results = [result("开始游戏", 0.45), result("重新开始游戏"), result("游戏更新")]
        self.assertIsNone(find_text(results, "开始游戏"))

    def test_enlarged_start_prompt_accepts_full_or_split_labels(self):
        first = OCRResult(Rect(442, 542, 163, 27), 0.92, "APRESS")
        last = OCRResult(Rect(592, 542, 248, 27), 0.99, "TOSTART")
        prompt = OCRResult(Rect(442, 545, 398, 22), 0.99, "APRESSTOSTART")
        for parts in ([prompt], [first, last]):
            self.screen.read.side_effect = [[], parts, [result("退出")]]
            self.assertEqual(Screen.find_start_button(self.screen, self.image), (641, 556))
        mixed = [first, OCRResult(Rect(592, 495, 248, 27), 0.99, "TOSTART")]
        self.screen.read.side_effect = [[], mixed, [result("退出")]]
        self.assertIsNone(Screen.find_start_button(self.screen, self.image))

    def test_enlarged_fragmented_keyboard_prompt_is_reread_as_a_line(self):
        partial = OCRResult(Rect(453, 546, 108, 23), 0.99, "CLIC")
        full = OCRResult(Rect(431, 531, 418, 50), 0.99, "CLICK TO START")
        self.screen.read.side_effect = [[], [partial], [full], [result("退出")]]
        self.assertEqual(Screen.find_start_button(self.screen, self.image), (640, 556))

    def test_split_controller_start_requires_aligned_words_and_exit(self):
        first = OCRResult(Rect(488, 496, 184, 22), 0.97, "A PRESS TO")
        last = OCRResult(Rect(682, 497, 111, 18), 0.99, "START")
        self.screen.read.side_effect = [[result("OPRESSTO START")], [last, first], [result("退出")]]
        self.assertEqual(Screen.find_start_button(self.screen, self.image), (640, 506))
        self.screen.read.side_effect = [[], [first, last], []]
        self.assertIsNone(Screen.find_start_button(self.screen, self.image))
        for other in (OCRResult(Rect(682, 467, 111, 18), 0.99, "START"), OCRResult(last.box, 0.6, "START")):
            self.screen.read.side_effect = [[], [first, other], [result("退出")]]
            self.assertIsNone(Screen.find_start_button(self.screen, self.image))

    def test_world_requires_wheel_label_with_optional_input_hint(self):
        for text, expected in (
            ("功能轮盘Tab", True), ("功能轮盘", True), ("功能轮盘 LB", True),
            ("冲刺Shift", False), ("冲刺RB", False), ("98%", False),
        ):
            with self.subTest(text=text):
                self.screen.read.return_value = [result(text)]
                self.assertEqual(Screen.in_world(self.screen, self.image), expected)

    def test_bright_ground_requires_second_exact_wheel_read(self):
        for label, expected in (("功能轮盘Tab", True), ("功育伦盘Tab", False)):
            self.screen.read.side_effect = [[result("功削能轮盘Tab")], [result(label)]]
            self.assertEqual(Screen.in_world(self.screen, self.image), expected)
            self.screen.read.assert_called_with(self.image, (1158, 681, 87, 21), line=True)

    def test_world_uses_the_wheel_with_either_character_control_layout(self):
        for controls in (("冲刺 Shift", "缓行 Ctrl"), ("观察", "奔跑", "Ctrl")):
            hints = [result(text) for text in controls]
            self.screen.read.return_value = [*hints, result("功能轮盘"), result("Tab")]
            self.assertTrue(Screen.in_world(self.screen, self.image))
            self.screen.read.return_value = hints
            self.assertFalse(Screen.in_world(self.screen, self.image))

    def test_controller_requires_exact_wheel_read_after_partial_button_label(self):
        for label, expected in (("功能轮盘LB", True), ("功能轮盘B", False)):
            self.screen.read.side_effect = [[result("跳跃A"), result("功能轮盘B")], [result(label)]]
            self.assertEqual(Screen.in_world(self.screen, self.image), expected)
