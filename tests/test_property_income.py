import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import GameNavigator
from silverpalace.property_income import IncomeState, PropertyIncome, classify_income
from silverpalace.vision import Screen
from silverpalace.windows import TARGET_SIZE, Window


def field(text: str, confidence: float = 0.99) -> OCRResult:
    return OCRResult(Rect(156, 67, 92, 24), confidence, text)


class PropertyIncomeTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window)
        self.window.client_size.return_value = TARGET_SIZE
        self.screen = Mock(spec=Screen, window=self.window)
        self.screen.has_property_title.side_effect = lambda image: Screen.has_property_title(self.screen, image)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen.capture.return_value = self.image
        self.screen.read.return_value = []
        self.navigator = GameNavigator(self.screen, Mock())
        self.task = PropertyIncome(self.navigator, Mock())
        assistance = self.enterContext(patch("silverpalace.property_income.PropertyAssistance"))
        self.assistance = assistance.return_value
        self.assistance.is_report.return_value = False
        self.tile = (903, 384)
        self.menu_from_world = [None, self.tile, self.tile, None]
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))

    def test_capped_income_and_conflicting_status(self):
        self.assertEqual(classify_income({"已达上限"}), IncomeState.READY)
        self.assertIsNone(classify_income({"已达上限", "已领取"}))
        self.assertIsNone(classify_income({"已达上限", "00:48后可领取收益"}))

    def test_capped_income_label_can_be_read_separately_with_badge(self):
        self.image[64:74, 292:302, 2] = 255
        self.screen.read.side_effect = [[field("城市地产")], [field("已达上限", 0.65)], [field("已达上限")]]
        self.assertEqual(self.task.read_income(self.image), IncomeState.READY)

    def test_requires_city_property_and_income_labels_with_high_confidence(self):
        for title, label in (
            (field("城市地产", 0.5), field("当前可领取")),
            (field("城市地标"), field("当前可领取")),
            (field("城市地产"), field("当前可领取", 0.7)),
            (field("城市地产"), field("协助完成，可领取奖励")),
            (field("城市地产"), field("里程碑")),
        ):
            with self.subTest(title=title.text, label=label.text):
                self.screen.read.side_effect = [[title], [label]]
                self.assertIsNone(self.task.read_income(self.image))

    def test_missing_text_never_means_no_income(self):
        self.assertIsNone(classify_income(set()))
        self.assertIsNone(classify_income({"可领取奖励"}))

    def test_cooldown_and_explicit_empty_state_require_unambiguous_text(self):
        for text in ("暂无收益", "今日已领取", "05:00后可领取收益", "04：52 后可领取收益"):
            with self.subTest(text=text):
                self.assertEqual(classify_income({text}), IncomeState.UNAVAILABLE)
                self.assertIsNone(classify_income({"当前可领取", text}))

    def test_rechecks_income_after_hover_before_claiming(self):
        with patch.object(self.task, "read_income", return_value=None):
            with self.assertRaises(RuntimeError):
                self.task.claim()
        self.screen.click.assert_not_called()

    def test_ignores_similar_tile_outside_property_position(self):
        with patch.object(self.navigator, "find_menu_entry", return_value=(903, 304)):
            self.assertIsNone(self.task.find_tile(self.image))
        with patch.object(self.navigator, "find_menu_entry", return_value=(760, 384)):
            self.assertIsNone(self.task.find_tile(self.image))

    def test_unrecognized_world_does_not_open_menu(self):
        self.screen.in_world.return_value = False
        with self.assertRaises(TimeoutError):
            self.task.collect()
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_no_click_if_menu_changed_during_hover(self):
        with patch.object(self.task, "find_tile", side_effect=[None, self.tile, None]):
            with self.assertRaises(RuntimeError):
                self.task.collect()
        self.screen.press_escape.assert_called_once()
        self.screen.click.assert_not_called()

    def test_resumes_in_menu_and_retries_ignored_entry_once(self):
        with patch.object(self.task, "find_tile", return_value=self.tile):
            with self.assertRaises(TimeoutError):
                self.task.collect()
        self.assertEqual(self.screen.click.call_args_list, [call(self.tile), call(self.tile)])
        self.screen.press_escape.assert_not_called()

    def test_moved_tile_blocks_entry_retry(self):
        with patch.object(self.task, "find_tile", side_effect=[self.tile] * 4 + [(921, 384)]):
            with self.assertRaises(RuntimeError):
                self.task.collect()
        self.screen.click.assert_called_once_with(self.tile)
        self.screen.press_escape.assert_not_called()

    def test_entry_finishing_during_retry_prevents_second_click(self):
        with patch.object(self.task, "find_tile", side_effect=[self.tile] * 4 + [None]):
            with patch.object(self.task, "read_income", return_value=IncomeState.READY):
                self.task.open_property(self.image)
        self.screen.click.assert_called_once_with(self.tile)

    def test_unrecognized_income_stops_before_collection_or_leaving(self):
        with patch.object(self.task, "find_tile", side_effect=self.menu_from_world):
            self.screen.read.return_value = []
            with self.assertRaises(TimeoutError):
                self.task.collect()
        self.screen.click.assert_called_once_with((903, 384))
        self.screen.press_escape.assert_called_once()

    def test_no_income_is_a_successful_return_without_collection(self):
        with patch.object(self.task, "find_tile", side_effect=self.menu_from_world):
            readings = [None, IncomeState.UNAVAILABLE, IncomeState.UNAVAILABLE, None]
            with patch.object(self.task, "read_income", side_effect=readings):
                self.task.collect()
        self.screen.click.assert_called_once_with((903, 384))
        self.assistance.collect_and_renew.assert_called_once_with()
        self.assertEqual(self.screen.press_escape.call_count, 2)

    def test_unconfirmed_assistance_stops_without_leaving_the_page(self):
        self.assistance.collect_and_renew.side_effect = TimeoutError()
        with patch.object(self.task, "read_income", return_value=IncomeState.UNAVAILABLE):
            with self.assertRaises(TimeoutError):
                self.task.collect()
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_resumes_report_then_checks_left_income_without_reopening_assistance(self):
        self.assistance.is_report.return_value = True
        with patch.object(self.task, "read_income", side_effect=[IncomeState.UNAVAILABLE] * 2 + [None]):
            self.task.collect()
        self.assistance.renew.assert_called_once_with()
        self.assistance.collect_and_renew.assert_not_called()
        self.screen.click.assert_not_called()
        self.screen.press_escape.assert_called_once()

    def test_resumes_on_property_page_without_reopening_menu(self):
        readings = [IncomeState.UNAVAILABLE] * 3 + [None]
        with patch.object(self.task, "read_income", side_effect=readings):
            self.task.collect()
        self.screen.click.assert_not_called()
        self.screen.press_escape.assert_called_once()
        self.task.report.assert_any_call("已从城市地产返回主世界")

    def test_cooldown_ending_during_return_still_leaves_without_clicking(self):
        readings = [IncomeState.UNAVAILABLE, IncomeState.UNAVAILABLE, IncomeState.READY, None]
        with patch.object(self.task, "read_income", side_effect=readings):
            self.task.collect()
        self.screen.click.assert_not_called()
        self.screen.press_escape.assert_called_once()

    def test_transient_title_misread_after_renewal_only_rechecks_the_exit(self):
        overview = [[field("城市地产")], [field("04：59后可领取收益")]]
        self.screen.read.side_effect = overview * 2 + [
            [field("图城市地产", 0.83)],
            [field("城市地产")], [field("04：52后可领取收益", 0.97)],
            [],
        ]
        self.screen.in_world.return_value = True
        self.task.collect()
        self.assistance.collect_and_renew.assert_called_once_with()
        self.screen.click.assert_not_called()
        self.screen.press_escape.assert_called_once()
        self.task.report.assert_any_call("已从城市地产返回主世界")

    def test_claim_result_must_be_confirmed_without_a_second_click(self):
        with patch.object(self.task, "read_income", return_value=IncomeState.READY):
            with self.assertRaises(TimeoutError):
                self.task.claim()
        self.screen.click.assert_called_once()
        self.screen.press_escape.assert_not_called()

    def test_successful_claim_waits_for_status_change_and_returns_to_world(self):
        readings = [
            None, None, IncomeState.READY, IncomeState.READY, None,
            IncomeState.UNAVAILABLE, IncomeState.UNAVAILABLE, None,
        ]
        with patch.object(self.task, "find_tile", side_effect=self.menu_from_world):
            with patch.object(self.task, "read_income", side_effect=readings):
                self.task.collect()
        self.assertEqual(self.screen.click.call_args_list, [call((903, 384)), call((163, 108))])
        self.assistance.collect_and_renew.assert_called_once_with()
        self.assertEqual(self.screen.press_escape.call_count, 2)
        self.task.report.assert_any_call("已确认领取地产收益")
