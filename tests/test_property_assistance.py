import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import GameNavigator
from silverpalace.property_assistance import PropertyAssistance
from silverpalace.vision import Screen
from silverpalace.windows import TARGET_SIZE, Window


def field(text: str, confidence: float = 0.99) -> OCRResult:
    return OCRResult(Rect(1050, 102, 134, 16), confidence, text)


class PropertyAssistanceTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window)
        self.window.client_size.return_value = TARGET_SIZE
        self.screen = Mock(spec=Screen, window=self.window)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen.capture.return_value = self.image
        self.screen.has_property_title.side_effect = lambda image: Screen.has_property_title(self.screen, image)
        self.navigator = GameNavigator(self.screen, Mock())
        self.assistance = PropertyAssistance(self.navigator, Mock())
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))

    def show_badge(self):
        self.image[86:94, 1240:1248] = (30, 71, 225)

    def test_unrecognized_assistance_never_means_ready(self):
        self.show_badge()
        for title, notice in (
            (field("城市地标"), field("协助完成，可领取奖励")),
            (field("城市地产"), field("协助完成，可领取奖励", 0.4)),
            (field("城市地产"), field("协助中")),
            (field("城市地产"), field("可领取奖励")),
            (field("城市地产"), field("当前可领取")),
        ):
            with self.subTest(title=title.text, notice=notice.text):
                self.screen.read.side_effect = [[title], [notice]]
                self.assertIsNone(self.assistance.read_completion(self.image))
        self.screen.click.assert_not_called()

    def test_prompt_and_badge_must_agree(self):
        self.screen.read.side_effect = [[field("城市地产")], [field("协助完成，可领取奖励")]]
        self.assertIsNone(self.assistance.read_completion(self.image))
        self.show_badge()
        for text in ("协助完成，可领取奖励", "协助完成, 可领取奖励"):
            self.screen.read.side_effect = [[field("城市地产")], [field(text)]]
            self.assertIs(self.assistance.read_completion(self.image), True)

    def test_no_completion_skips_without_clicks(self):
        self.screen.read.side_effect = [[field("城市地产")], []]
        self.assistance.collect_and_renew()
        self.screen.click.assert_not_called()

    def test_unreadable_notification_stops_without_clicks(self):
        self.show_badge()
        self.screen.read.return_value = [field("城市地产")]
        with self.assertRaises(TimeoutError):
            self.assistance.collect_and_renew()
        self.screen.click.assert_not_called()

    def test_completion_must_survive_hover(self):
        with patch.object(self.assistance, "read_completion", side_effect=[True, False]):
            with self.assertRaises(RuntimeError):
                self.assistance.collect_and_renew()
        self.screen.click.assert_not_called()

    def test_requires_report_and_both_exact_buttons(self):
        for title, close, action in (
            (field("奖励报告"), field("关闭"), field("一键协助")),
            (field("协助报告"), field("取消"), field("一键协助")),
            (field("协助报告"), field("关闭"), field("键协助")),
            (field("协助报告"), field("关闭"), field("一键协助", 0.5)),
        ):
            with self.subTest(title=title.text, close=close.text, action=action.text):
                self.screen.read.side_effect = [[title], [close], [action]]
                self.assertIsNone(self.assistance.find_renew_button(self.image))

    def test_does_not_repeat_claim_when_report_fails_to_appear(self):
        with patch.object(self.assistance, "read_completion", return_value=True):
            self.screen.read.return_value = []
            with self.assertRaises(TimeoutError):
                self.assistance.collect_and_renew()
        self.screen.click.assert_called_once_with((1225, 109))

    def test_changed_report_blocks_renewal(self):
        with patch.object(self.assistance, "find_renew_button", side_effect=[(810, 657), None]):
            with self.assertRaises(RuntimeError):
                self.assistance.renew()
        self.screen.click.assert_not_called()

    def test_unconfirmed_renewal_never_repeats_one_click_assistance(self):
        with patch.object(self.assistance, "find_renew_button", return_value=(810, 657)):
            with patch.object(self.assistance, "confirm_renewal", return_value=None):
                with self.assertRaises(TimeoutError):
                    self.assistance.renew()
        self.screen.click.assert_called_once_with((810, 657))

    def test_confirm_renewal_requires_start_notice_or_positive_full_capacity(self):
        for slots, expected in (
            (field("1/1"), True), (field("2 / 2"), True), (field("0/0"), None),
            (field("0/1"), None), (field("1/2"), None), (field("1/1", 0.5), None),
            (field("1"), None), (field("购买率：100% 1/1"), None),
        ):
            with self.subTest(slots=slots.text):
                self.screen.read.side_effect = [[field("城市地产")], [], [], [slots]]
                self.assertIs(self.assistance.confirm_renewal(self.image), expected)

    def test_old_badge_prevents_false_confirmation(self):
        self.show_badge()
        self.screen.read.side_effect = [[field("城市地产")], [field("协助完成，可领取奖励")]]
        self.assertIsNone(self.assistance.confirm_renewal(self.image))

    def test_claim_then_renew_once_through_report_animation(self):
        ready = self.image.copy()
        ready[86:94, 1240:1248] = (30, 71, 225)
        self.screen.capture.side_effect = [ready, ready, self.image, self.image, self.image, self.image]
        overview = [[field("城市地产")], [field("协助完成，可领取奖励")]]
        button = OCRResult(Rect(770, 640, 80, 35), 0.99, "一键协助")
        report = [[field("协助报告")], [field("关闭")], [button]]
        started = [[field("城市地产")], [], [field("协助开始")]]
        self.screen.read.side_effect = overview * 2 + [[]] + report * 2 + started
        self.assistance.collect_and_renew()
        self.assertEqual(self.screen.click.call_args_list, [call((1225, 109)), call((810, 657))])
        self.screen.press_escape.assert_not_called()
