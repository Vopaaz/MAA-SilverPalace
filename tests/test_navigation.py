import unittest
from itertools import count
from unittest.mock import Mock, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import GameNavigator
from silverpalace.vision import Screen
from silverpalace.windows import TARGET_SIZE, Window


class NavigationTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window)
        self.window.client_size.return_value = TARGET_SIZE
        self.screen = Mock(spec=Screen, window=self.window)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen.capture.return_value = self.image
        self.navigator = GameNavigator(self.screen, Mock())
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))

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
        with self.assertRaises(RuntimeError):
            self.navigator.return_to_world(lambda image: False)
        self.screen.press_escape.assert_not_called()
