import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import GameNavigator, RecoveredTaskFailure, UnrecoveredTaskFailure
from silverpalace.vision import CaptureError, Screen
from silverpalace.windows import TARGET_SIZE, Window


class NavigationTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window)
        self.window.client_size.return_value = TARGET_SIZE
        self.screen = Mock(spec=Screen, window=self.window)
        self.screen.read.return_value = []
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen.capture.return_value = self.image
        self.navigator = GameNavigator(self.screen, Mock())
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))

    def test_stop_during_combat_releases_both_types_of_input(self):
        self.navigator.wait.side_effect = [None, InterruptedError(), None, InterruptedError()]
        with self.assertRaises(InterruptedError):
            self.navigator.hold_key(ord("W"), 0.35)
        self.assertEqual(self.screen.set_key_pressed.call_args_list, [call(ord("W"), True), call(ord("W"), False)])
        with self.assertRaises(InterruptedError):
            self.navigator.hold_attack(0.75)
        self.assertEqual(self.screen.set_attack_pressed.call_args_list, [call(True), call(False)])

    def test_hidden_game_blocks_combat_and_swipe(self):
        self.window.get_visible_game_point.return_value = None
        for action in (
            lambda: self.navigator.hold_attack(1),
            lambda: self.navigator.turn_camera(210),
            lambda: self.navigator.press_key(ord("F"), "F"),
            lambda: self.navigator.click_combat_button(2),
            lambda: self.navigator.swipe_verified((20, 40), (20, 300), lambda image: True),
        ):
            with self.assertRaises(RuntimeError):
                action()
        self.screen.set_attack_pressed.assert_not_called()
        self.screen.turn_camera.assert_not_called()
        self.screen.press_key.assert_not_called()
        self.screen.click_combat_button.assert_not_called()
        self.screen.swipe.assert_not_called()

    def test_turn_splits_large_offsets_and_stops_when_focus_is_lost(self):
        self.navigator.turn_camera(-615)
        self.assertEqual(self.screen.turn_camera.call_args_list, [call(-260), call(-260), call(-95)])
        self.window.get_visible_game_point.side_effect = [(640, 360), None]
        with self.assertRaises(RuntimeError):
            self.navigator.turn_camera(615)
        self.assertEqual(self.screen.turn_camera.call_count, 4)
        self.screen.turn_camera.assert_called_with(260)

    def test_menu_entry_requires_another_known_label(self):
        entry = OCRResult(Rect(890, 391, 26, 16), 0.99, "地产")
        self.screen.read.return_value = [entry]
        self.assertIsNone(self.navigator.find_menu_entry(self.image, "地产"))
        self.screen.read.return_value = [entry, OCRResult(Rect(950, 391, 54, 16), 0.96, "银河商港")]
        self.assertEqual(self.navigator.find_menu_entry(self.image, "地产"), (903, 383))

    def test_changed_window_or_image_size_blocks_navigation(self):
        self.window.client_size.return_value = (2560, 1440)
        with self.assertRaises(RuntimeError):
            self.navigator.press_escape()
        self.screen.press_escape.assert_not_called()
        self.window.client_size.return_value = TARGET_SIZE
        self.screen.capture.return_value = self.image[:710]
        with self.assertRaises(RuntimeError):
            self.navigator.click_verified((903, 383), lambda image: True)
        self.screen.click.assert_not_called()

    def test_world_requires_consecutive_frames(self):
        self.screen.in_world.side_effect = [True, False, True, True]
        self.navigator.wait_for_world()
        self.assertEqual(self.screen.capture.call_count, 4)

    def test_no_input_if_screen_cannot_be_focused_or_point_is_covered(self):
        self.window.focus_game.return_value = False
        self.window.hover_game_point.return_value = False
        with self.assertRaises(RuntimeError):
            self.navigator.press_escape()
        with self.assertRaises(RuntimeError):
            self.navigator.click_verified((900, 380), lambda image: True)
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_waits_for_focus_once_before_navigation(self):
        self.window.focus_game.side_effect = [False, False, True]
        report = Mock()
        self.navigator.wait_for_foreground(report)
        report.assert_called_once()
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_focus_timeout_prevents_input(self):
        self.window.focus_game.return_value = False
        with self.assertRaises(TimeoutError):
            self.navigator.wait_for_foreground(Mock())
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_temporary_focus_loss_survives_the_first_timeout_without_input(self):
        report = Mock()
        self.window.focus_game.side_effect = [False] * 36 + [True]
        self.navigator.wait_for_foreground(report)
        self.assertEqual(report.call_count, 2)
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_hover_requires_fresh_confirmation(self):
        with self.assertRaises(RuntimeError):
            self.navigator.click_verified((900, 380), lambda image: False)
        self.screen.click.assert_not_called()

    def test_window_covered_after_hover_blocks_click(self):
        self.window.get_visible_game_point.return_value = None
        with self.assertRaises(RuntimeError):
            self.navigator.click_verified((903, 383), lambda image: True)
        self.screen.click.assert_not_called()

    def test_cancelled_after_verification_does_not_click(self):
        def cancel(image):
            self.navigator.wait.side_effect = InterruptedError()
            return True

        with self.assertRaises(InterruptedError):
            self.navigator.click_verified((900, 380), cancel)
        self.screen.click.assert_not_called()

    def test_unknown_destination_never_receives_a_second_escape(self):
        self.screen.in_world.return_value = False
        self.screen.read.return_value = []
        source = Mock(side_effect=[True, False])
        with self.assertRaises(TimeoutError):
            self.navigator.return_to_world(source)
        self.screen.press_escape.assert_called_once()

    def test_returning_straight_to_world_does_not_open_menu_again(self):
        self.screen.in_world.return_value = True
        self.navigator.return_to_world(Mock(side_effect=[True, False]))
        self.screen.press_escape.assert_called_once()

    def test_return_through_menu_confirms_the_menu_twice_before_escape(self):
        self.screen.in_world.side_effect = [False, False, True, True]
        with patch.object(self.navigator, "find_menu_entry", return_value=(903, 383)) as find_entry:
            self.navigator.return_to_world(Mock(side_effect=[True, False]))
        self.assertEqual(find_entry.call_count, 2)
        self.assertEqual(self.screen.press_escape.call_count, 2)

    def test_retries_only_if_still_on_the_original_page(self):
        self.screen.in_world.return_value = True
        self.navigator.return_to_world(Mock(side_effect=[True, True, True]))
        self.assertEqual(self.screen.press_escape.call_count, 2)

    def test_does_not_retry_if_return_animation_finishes_before_confirmation(self):
        self.screen.in_world.return_value = True
        self.navigator.return_to_world(Mock(side_effect=[True, True, False]))
        self.screen.press_escape.assert_called_once()

    def test_changed_page_before_return_prevents_escape(self):
        source = Mock(return_value=False)
        with self.assertRaises(RuntimeError):
            self.navigator.return_to_world(source)
        self.assertEqual(source.call_count, 2)
        self.screen.press_escape.assert_not_called()

    def test_recovery_from_world_confirms_without_sending_input(self):
        self.screen.in_world.return_value = True
        task = Mock(side_effect=TimeoutError("未找到入口"))
        report = Mock()
        with self.assertRaises(RecoveredTaskFailure):
            self.navigator.run_with_recovery(task, Mock(return_value=False), report)
        task.assert_called_once()
        self.assertIn("**当前任务失败。未找到入口**", report.call_args.args[0])
        self.assertEqual(self.screen.in_world.call_count, 3)
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_recovery_leaves_known_task_page_and_confirms_world(self):
        self.screen.in_world.side_effect = [False, False, True, True, True, True]
        page = Mock(return_value=True)
        with self.assertRaises(RecoveredTaskFailure):
            self.navigator.run_with_recovery(Mock(side_effect=RuntimeError()), page, Mock())
        self.assertEqual(page.call_count, 2)
        self.screen.press_escape.assert_called_once()
        self.screen.click.assert_not_called()

    def test_recovery_exits_known_main_menu_when_entry_was_missing(self):
        self.screen.in_world.side_effect = [False, False, True, True, True, True]
        with patch.object(self.navigator, "find_menu_entry", return_value=(903, 383)):
            self.navigator.recover_world(Mock(return_value=False))
        self.screen.press_escape.assert_called_once()
        self.screen.click.assert_not_called()

    def test_recovery_never_dismisses_a_popup_even_with_visible_page_title(self):
        for text in ("确认", "请选择一种奖励", "自选", "取消", "获得道具", "已获得"):
            with self.subTest(text=text):
                self.screen.read.return_value = [OCRResult(Rect(630, 400, 40, 22), 0.99, text)]
                with self.assertRaises(UnrecoveredTaskFailure) as caught:
                    self.navigator.run_with_recovery(Mock(side_effect=TimeoutError()), Mock(return_value=True), Mock())
                self.assertNotIsInstance(caught.exception, RecoveredTaskFailure)
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_unknown_page_blocks_recovery_without_sending_escape(self):
        self.screen.in_world.return_value = False
        with self.assertRaises(TimeoutError):
            self.navigator.recover_world(Mock(return_value=False))
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_cancellation_or_capture_failure_does_not_attempt_recovery(self):
        for error in (InterruptedError(), CaptureError()):
            with self.assertRaises(type(error)):
                self.navigator.run_with_recovery(Mock(side_effect=error), Mock(), Mock())
        self.screen.capture.assert_not_called()
        self.screen.press_escape.assert_not_called()

    def test_cancellation_during_recovery_does_not_send_escape(self):
        self.screen.in_world.return_value = False
        self.navigator.wait.side_effect = [None, None, InterruptedError()]
        with self.assertRaises(InterruptedError):
            self.navigator.run_with_recovery(Mock(side_effect=TimeoutError()), Mock(return_value=True), Mock())
        self.screen.press_escape.assert_not_called()
