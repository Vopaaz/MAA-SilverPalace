import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import GameNavigator
from silverpalace.vision import Screen
from silverpalace.warrant import WarrantRewards, WarrantTab
from silverpalace.windows import TARGET_SIZE, Window


def field(text, box=(65, 22, 54, 18), confidence=0.99):
    return OCRResult(Rect(*box), confidence, text)


def record_reward_fields():
    return [
        field("获得道具", (592, 140, 96, 30)),
        field("解锁「真相的通途」可额外获取", (531, 386, 216, 22)),
        field("解锁「真理的信标」", (458, 640, 128, 20)),
        field("确认", (735, 641, 32, 19)),
    ]


class WarrantTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window)
        self.window.client_size.return_value = TARGET_SIZE
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen = Mock(spec=Screen, window=self.window)
        self.screen.capture.return_value = self.image
        self.screen.read.return_value = []
        self.screen.find_reward_notice.side_effect = lambda image: Screen.find_reward_notice(self.screen, image)
        self.navigator = GameNavigator(self.screen, Mock())
        self.task = WarrantRewards(self.navigator, Mock())
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))

    def test_menu_needs_map_and_warrant_in_expected_position(self):
        warrant = field("侦探行令", (951, 311, 52, 16))
        world_map = field("地图", (1034, 311, 35, 16))
        self.screen.read.return_value = [warrant]
        self.assertIsNone(self.task.find_tile(self.image))
        self.screen.read.return_value = [world_map, warrant]
        self.assertEqual(self.task.find_tile(self.image), (977, 303))
        self.screen.read.return_value = [world_map, field("侦探行令", (876, 311, 57, 16))]
        self.assertIsNone(self.task.find_tile(self.image))

    def test_unconfirmed_tab_blocks_navigation(self):
        for fields in ([], [field("纪事")], [field("侦探行令"), field("行录"), field("纪事")]):
            with self.subTest(fields=fields):
                self.screen.read.return_value = fields
                with self.assertRaises(TimeoutError):
                    self.task.switch_to(WarrantTab.CHRONICLES)
        self.screen.click.assert_not_called()

    def test_incomplete_header_needs_a_second_read_of_the_full_title(self):
        header = [field("探行令"), field("纪事", (69, 40, 39, 22))]
        self.screen.read.side_effect = [header, [field("侦探行令")]]
        self.assertEqual(self.task.read_tab(self.image), WarrantTab.CHRONICLES)
        self.screen.read.assert_called_with(self.image, (67, 22, 60, 18), line=True)
        self.screen.read.side_effect = [header, [field("探行令")]]
        self.assertIsNone(self.task.read_tab(self.image))

    def test_tab_change_while_hovering_aborts_click(self):
        with patch.object(self.task, "read_tab", side_effect=[WarrantTab.RECORD, None]):
            with self.assertRaises(RuntimeError):
                self.task.switch_to(WarrantTab.CHRONICLES)
        self.screen.click.assert_not_called()

    def test_retry_navigation_only_when_still_on_the_original_tab(self):
        record = WarrantTab.RECORD
        chronicles = WarrantTab.CHRONICLES
        with patch.object(self.task, "read_tab", side_effect=[record, record, record, record, chronicles]):
            self.task.switch_to(chronicles)
        self.assertEqual(self.screen.click.call_args_list, [call((592, 42)), call((592, 42))])

    def test_unknown_page_after_switch_does_not_receive_retry(self):
        with patch.object(self.task, "read_tab", side_effect=[WarrantTab.RECORD, None]):
            with patch.object(self.navigator, "wait_for", side_effect=[WarrantTab.RECORD, TimeoutError()]):
                with self.assertRaises(TimeoutError):
                    self.task.switch_to(WarrantTab.CHRONICLES)
        self.screen.click.assert_called_once_with((592, 42))

    def test_single_button_reads_the_full_caption_as_one_line(self):
        self.screen.read.return_value = [field("一键收取", (895, 642, 80, 30))]
        self.assertEqual(self.task.find_claim_button(self.image), (935, 657))
        self.screen.read.assert_called_once_with(self.image, (895, 642, 80, 30), line=True)

    def test_record_empty_skips_paid_controls(self):
        self.screen.read.side_effect = [
            [field("侦探行令"), field("行录")],
            [field("等级购买"), field("解锁「真理的信标」", (1080, 647, 129, 23))],
        ]
        self.task.claim_available(WarrantTab.RECORD)
        self.screen.click.assert_not_called()

    def test_wrong_text_position_or_low_confidence_cannot_trigger_a_claim(self):
        for button in (
            field("一键收取", (1080, 647, 129, 23)),
            field("一键收取", (892, 172, 56, 19)),
            field("一键收取", (897, 648, 63, 22), 0.6),
            field("等级购买", (897, 648, 63, 22)),
            field("一键解锁", (897, 648, 63, 22)),
        ):
            with self.subTest(button=button.text):
                self.screen.read.return_value = [button]
                self.assertIsNone(self.task.find_claim_button(self.image))

    def test_red_dot_with_missing_claim_button_is_not_success(self):
        self.image[12:22, 550:560] = (30, 61, 239)
        self.screen.read.side_effect = [[field("侦探行令"), field("行录")], []]
        with self.assertRaises(RuntimeError):
            self.task.claim_available(WarrantTab.RECORD)
        self.screen.click.assert_not_called()

    def test_chronicles_still_marked_after_claim_blocks_switch_to_record(self):
        self.image[15:23, 611:620] = (30, 61, 239)
        with patch.object(self.task, "read_tab", return_value=WarrantTab.CHRONICLES):
            with self.assertRaisesRegex(RuntimeError, "红点"):
                self.task.claim_available(WarrantTab.CHRONICLES)
            self.assertIsNone(self.task.read_result(self.image, WarrantTab.CHRONICLES))
        self.screen.click.assert_not_called()

    def test_new_record_badge_does_not_block_chronicle_confirmation(self):
        self.image[15:23, 551:560] = (30, 61, 239)
        with patch.object(self.task, "read_tab", return_value=WarrantTab.CHRONICLES):
            self.assertIs(self.task.read_result(self.image, WarrantTab.CHRONICLES), True)
        self.screen.click.assert_not_called()

    def test_full_weekly_experience_skips_chronicles_but_claims_record(self):
        self.image[15:23, 611:620] = (30, 61, 239)
        chronicles = [field("侦探行令"), field("纪事")]
        record = [field("侦探行令"), field("行录")]
        claim = [field("一键收取", (895, 642, 80, 30))]
        limit = [field("本周经验上限：12000/12000", (945, 169, 153, 14))]
        self.screen.read.side_effect = [
            chronicles, chronicles, limit,
            chronicles, chronicles, record, record,
            record, claim, record, claim, [], record, [],
        ]
        self.task.collect_rewards()
        self.assertEqual(self.screen.click.call_args_list, [call((531, 42)), call((935, 657))])

    def test_limit_notice_resolves_persistent_button_only_on_chronicles(self):
        notice = field("已达本周经验上限", (583, 94, 121, 20))
        claim = field("一键收取", (895, 642, 80, 30))
        for tab in WarrantTab:
            self.screen.read.return_value = [field("侦探行令"), field(tab.value), claim, notice]
            expected = True if tab == WarrantTab.CHRONICLES else None
            self.assertIs(self.task.read_result(self.image, tab), expected)
        self.screen.click.assert_not_called()

    def test_weekly_limit_needs_reliable_position_and_full_counter(self):
        counter = (944, 165, 155, 20)
        for item in (
            field("本周经验上限：11900/12000", counter),
            field("本周经验上限：0/0", counter),
            field("本周经验上限：12000/12000", counter, 0.7),
            field("本周经验上限：12000/12000"),
            field("已达本周经验上限", counter),
        ):
            self.screen.read.return_value = [item]
            self.assertFalse(self.task.reached_weekly_limit(self.image))

    def test_unconfirmed_claim_is_not_repeated_or_dismissed(self):
        with patch.object(self.task, "read_tab", return_value=WarrantTab.RECORD):
            with patch.object(self.task, "find_claim_button", return_value=(930, 658)):
                with self.assertRaises(TimeoutError):
                    self.task.claim_available(WarrantTab.RECORD)
        self.screen.click.assert_called_once_with((930, 658))
        self.screen.press_escape.assert_not_called()

    def test_reward_selection_is_never_dismissed(self):
        self.screen.read.return_value = [
            field("已获得", (604, 140, 70, 29)), field("请选择一种奖励"), field("点击空白区域关闭", (578, 648, 122, 22))
        ]
        with patch.object(self.task, "read_tab", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "手动选择"):
                self.task.confirm_claim(WarrantTab.RECORD)
        self.screen.click.assert_not_called()
        self.screen.press_escape.assert_not_called()

    def test_unknown_dialog_is_left_open(self):
        self.screen.read.return_value = [field("确认购买"), field("确定", (540, 620, 200, 22))]
        with patch.object(self.task, "read_tab", return_value=None):
            with self.assertRaises(TimeoutError):
                self.task.confirm_claim(WarrantTab.RECORD)
        self.screen.click.assert_not_called()
        self.screen.press_escape.assert_not_called()

    def test_reward_notice_requires_title_and_close_hint_in_expected_regions(self):
        title = field("已获得", (604, 140, 70, 29))
        close = field("点击空白区域关闭", (578, 648, 122, 22))
        for fields in ([title], [close], [title, field("点击空白区域关闭")], [field("已获得"), close]):
            self.screen.read.return_value = fields
            self.assertIsNone(self.screen.find_reward_notice(self.image))

    def test_record_confirmation_requires_all_four_labels_in_position(self):
        fields = record_reward_fields()
        self.screen.read.return_value = fields
        self.assertEqual(self.task.find_record_confirmation(self.image), (751, 650))
        for index, label in enumerate(fields):
            with self.subTest(label=label.text):
                self.screen.read.return_value = fields[:index] + fields[index + 1:]
                self.assertIsNone(self.task.find_record_confirmation(self.image))
                self.screen.read.return_value = fields[:index] + [field(label.text)] + fields[index + 1:]
                self.assertIsNone(self.task.find_record_confirmation(self.image))

    def test_record_confirmation_rejects_purchase_or_selection_prompts(self):
        for warning in ("确认购买", "自选"):
            with self.subTest(warning=warning):
                self.screen.read.return_value = record_reward_fields() + [field(warning, (600, 220, 80, 20))]
                self.assertIsNone(self.task.find_record_confirmation(self.image))

    def confirm_record_reward(self, hovered_fields):
        self.screen.find_reward_notice.side_effect = None
        self.screen.find_reward_notice.return_value = None
        self.screen.read.side_effect = [record_reward_fields(), hovered_fields]
        with patch.object(self.task, "read_tab", side_effect=[None, WarrantTab.RECORD]):
            with patch.object(self.task, "find_claim_button", return_value=None):
                self.task.confirm_claim(WarrantTab.RECORD)

    def test_record_confirmation_clicks_only_the_right_button_once(self):
        self.confirm_record_reward(record_reward_fields())
        self.screen.click.assert_called_once_with((751, 650))

    def test_record_confirmation_rechecks_unlock_label_before_clicking(self):
        with self.assertRaises(RuntimeError):
            self.confirm_record_reward([item for item in record_reward_fields() if item.text != "解锁「真理的信标」"])
        self.window.hover_game_point.assert_called_once_with((751, 650))
        self.screen.click.assert_not_called()

    def test_resume_record_confirmation_then_recheck_both_tabs(self):
        self.screen.read.return_value = record_reward_fields()
        with patch.object(self.task, "confirm_claim") as confirm, patch.object(self.task, "collect_rewards") as collect:
            with patch.object(self.navigator, "return_to_world") as leave:
                self.task.collect()
        confirm.assert_called_once_with(WarrantTab.RECORD)
        collect.assert_called_once()
        leave.assert_called_once_with(self.task.has_title)
        self.screen.press_escape.assert_not_called()

    def test_dismisses_only_a_confirmed_reward_notice_once(self):
        notice = [field("已获得", (604, 140, 70, 29)), field("点击空白区域关闭", (578, 648, 122, 22))]
        self.screen.read.side_effect = [notice, notice, [], []]
        with patch.object(self.task, "read_tab", return_value=WarrantTab.RECORD):
            self.task.confirm_claim(WarrantTab.RECORD)
        self.screen.click.assert_called_once_with((639, 659))

    def test_celebration_replaced_by_selection_during_hover(self):
        self.screen.read.side_effect = [
            [field("已获得", (604, 140, 70, 29)), field("点击空白区域关闭", (578, 648, 122, 22))],
            [field("请选择奖励")],
        ]
        with patch.object(self.task, "read_tab", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "手动选择"):
                self.task.confirm_claim(WarrantTab.RECORD)
        self.window.hover_game_point.assert_called_once_with((639, 659))
        self.screen.click.assert_not_called()

    def test_single_claim_with_confirmed_return_to_record(self):
        record = [field("侦探行令"), field("行录")]
        claim = [field("一键收取", (897, 648, 66, 20))]
        self.screen.read.side_effect = [record, claim, record, claim, [], record, []]
        self.task.claim_available(WarrantTab.RECORD)
        self.screen.click.assert_called_once_with((930, 658))

    def test_experience_claim_unlocks_record_rewards_in_same_run(self):
        record = [field("侦探行令"), field("行录")]
        chronicles = [field("侦探行令"), field("纪事")]
        claim = [field("一键收取", (895, 642, 80, 30))]
        self.screen.read.side_effect = [
            record, record, chronicles, chronicles,
            chronicles, [], claim, chronicles, claim, [], chronicles, [],
            chronicles, chronicles, record, record,
            record, claim, record, claim, [], record, [],
        ]
        self.task.collect_rewards()
        self.assertEqual(self.screen.click.call_args_list, [
            call((592, 42)), call((935, 657)), call((531, 42)), call((935, 657)),
        ])
