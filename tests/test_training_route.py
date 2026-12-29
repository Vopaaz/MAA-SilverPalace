import unittest
from unittest.mock import Mock

from maa.define import OCRResult, Rect

from silverpalace.reward_navigation import RewardSearch
from silverpalace.training_route import (
    TrainingRoute, check_training_prompt, find_travel, has_interaction, identify_training_map, is_training_list,
)
from silverpalace.training_pages import read_weekly_remaining


def field(word, x, y):
    return OCRResult(Rect(x - 16, y - 9, 32, 18), 0.99, word)


def purification_map():
    return [
        field("纯化实验", 986, 40), field("可获得奖励：", 964, 514),
        field("消耗精力：30", 1083, 613), field("快速移动", 1084, 658),
        OCRResult(Rect(916, 111, 321, 18), 0.99, "液态白银的应用离不开反应釜技术，古老的提"),
        OCRResult(Rect(914, 174, 324, 19), 0.99, "所以，带上你的反应釜去战斗、去实验吧，你"),
        OCRResult(Rect(914, 194, 324, 20), 0.99, "的实验成果能够推动反应釜发展，联合矿物公"),
    ]


class TrainingRouteTest(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.route = TrainingRoute(self.nav, Mock())
        self.map = [field("实战锻炼", 970, 39), field("消耗精力：30", 1082, 613), field("快速移动", 1083, 657)]
        self.site = [field("实战锻炼", 555, 237), field("日常筹备", 556, 257)]
        self.prompt = [field("F", 753, 344), field("开始历练", 815, 344)]

    def test_travel_matches_only_the_requested_card(self):
        self.assertEqual(find_travel(self.map, "实战锻炼"), (1083, 657))
        self.assertIsNone(find_travel(self.map, "资金筹集"))
        for label in ("前往", "取消", "资金筹集", "确认", "高效作战"):
            self.assertIsNone(find_travel([*self.map, field(label, 400, 600)], "实战锻炼"))
        with self.assertRaises(RuntimeError):
            find_travel([*self.map, field("是否补充精力", 630, 345)], "实战锻炼")

    def test_purification_description_waits_for_the_destination_before_travel(self):
        for text in ("动反应釜发", "所以，带上你的反应釜去占"):
            self.assertIsNone(find_travel([field(text, 1100, 194)], "纯化实验"))
        self.assertEqual(find_travel(purification_map(), "纯化实验"), (1084, 658))
        self.assertIsNone(find_travel(purification_map(), "燃烧实验"))

    def test_reactor_description_is_not_an_exemption_for_other_prompts(self):
        for warning in ("反应釜", "反应釜 晶体", "反应釜技术购买", "反应釜技术与反应釜晶体", "补充精力", "请选择奖励"):
            with self.subTest(warning=warning), self.assertRaises(RuntimeError):
                find_travel([*purification_map(), field(warning, 976, 160)], "纯化实验")
        with self.assertRaises(RuntimeError):
            find_travel([*purification_map(), field("反应釜技术", 650, 320)], "纯化实验")
        with self.assertRaises(RuntimeError):
            check_training_prompt(purification_map())

    def test_map_recovery_requires_matching_title_cost_and_fresh_controls(self):
        fields = purification_map()
        self.assertEqual(identify_training_map(fields), "纯化实验")
        for index in range(4):
            self.assertIsNone(identify_training_map(fields[:index] + fields[index + 1:]))
        self.assertIsNone(identify_training_map([*fields, field("确认", 640, 400)]))
        self.assertIsNone(identify_training_map([*fields[:2], field("消耗精力：60", 1083, 613), *fields[3:]]))
        self.nav.screen.read.side_effect = [fields, [*fields, field("取消", 640, 400)]]
        self.assertTrue(self.route.leave_interrupted_map(Mock()))
        verify = self.nav.return_to_world.call_args.args[0]
        self.assertFalse(verify(Mock()))
        self.nav.click_verified.assert_not_called()

    def test_walk_only_while_target_is_in_front_and_stop_at_prompt(self):
        self.nav.screen.in_world.return_value = True
        self.nav.screen.read.side_effect = [[], self.site, self.prompt]
        self.route.approach("实战锻炼")
        self.nav.hold_key.assert_called_once_with(ord("W"), 0.3)

    def test_interrupted_list_needs_the_header_categories_and_no_dialog(self):
        fields = [
            field("待办事项", 95, 29), field("历练", 92, 51), field("培养目标", 226, 216),
            field("日常筹备", 226, 281), field("潜质探索", 226, 346),
        ]
        self.assertTrue(is_training_list(fields))
        self.assertFalse(is_training_list(fields[1:]))
        self.assertFalse(is_training_list([*fields, field("确认", 634, 407)]))
        with self.assertRaises(RuntimeError):
            is_training_list([*fields, field("补充精力", 615, 307)])

    def test_travel_waits_for_the_sliding_map_panel_to_settle(self):
        self.nav.screen.in_world.return_value = False
        self.nav.screen.read.side_effect = [
            [field("护卫的刚韧", 1002, 39), field("快速移动", 1094, 657)],
            [field("护卫的刚韧", 993, 39), field("快速移动", 1084, 657)],
            self.map,
            [field("护卫的刚韧", 993, 39), field("快速移动", 1084, 657)],
            [field("护卫的刚韧", 994, 39), field("快速移动", 1083, 657)],
        ]
        self.route.wait_for_destination("护卫的刚韧")
        detect = self.nav.wait_for.call_args.args[0]
        self.assertEqual([detect(Mock()) for _ in range(5)], [None, None, None, None, (1083, 657)])

    def test_direct_preview_skips_map_and_world_interaction(self):
        self.nav.screen.in_world.return_value = False
        self.nav.screen.read.return_value = [
            field("告别与焚毁", 106, 43), field("奖励预览：", 1001, 522), field("进入历练", 1112, 658),
        ]
        self.nav.wait_for.side_effect = lambda identify, *args, **kwargs: identify(Mock())
        self.assertIsNone(self.route.wait_for_destination("资金筹集"))
        self.route.open_stage("告别与焚毁")
        self.nav.click_verified.assert_not_called()
        self.nav.press_key.assert_not_called()

    def test_retry_travel_only_if_same_dungeon_and_button_are_still_visible(self):
        self.nav.screen.in_world.return_value = False
        self.nav.screen.read.return_value = self.map
        self.route.start_travel((1083, 657), "实战锻炼")
        self.assertEqual(self.nav.click_verified.call_count, 2)
        verify = self.nav.click_verified.call_args.args[1]
        self.nav.screen.read.return_value = [*self.map, field("确定", 500, 450)]
        self.assertFalse(verify(self.nav.capture()))
        self.nav.click_verified.reset_mock()
        self.route.start_travel((1083, 657), "实战锻炼")
        self.nav.click_verified.assert_called_once()

    def test_reappearing_hourglass_is_not_a_reward_beam(self):
        self.nav.screen.read.return_value = [field("实战锻炼", 498, 165), field("日常筹备", 498, 191)]
        with self.assertRaisesRegex(RuntimeError, "重新出现历练入口"):
            RewardSearch(self.nav, Mock()).check_entrance(self.nav.capture())
        self.nav.hold_key.assert_not_called()
        self.nav.press_key.assert_not_called()

    def test_nearby_interaction_still_requires_a_matching_title_and_category(self):
        self.nav.screen.in_world.return_value = True
        nearby = [field("实战锻炼", 786, 111), field("日常筹备", 787, 141)]
        for dungeon, expected in (("实战锻炼", True), ("资金筹集", False)):
            self.nav.screen.read.side_effect = [[], self.prompt, nearby]
            self.assertEqual(self.route.is_near_entrance(self.nav.capture(), dungeon), expected)

    def test_unrelated_or_distant_markers_do_not_trigger_movement(self):
        self.nav.screen.in_world.return_value = True
        for labels in ([], self.site[:1], [field("实战锻炼", 379, 237), field("日常筹备", 379, 257)]):
            self.nav.screen.read.return_value = labels
            self.route.approach("实战锻炼")
        self.nav.screen.read.return_value = self.site
        self.route.approach("资金筹集")
        self.nav.hold_key.assert_not_called()

    def test_missing_or_unrelated_key_hint_does_not_interact(self):
        self.assertFalse(has_interaction(self.prompt[1:], ("开始历练",)))
        self.assertFalse(has_interaction([field("F", 770, 286), self.prompt[1]], ("开始历练",)))

    def test_entrance_rechecks_the_key_when_the_label_is_clear(self):
        self.nav.screen.in_world.return_value = True
        self.nav.screen.read.side_effect = [[field("开启历练", 735, 375)], [field("F", 630, 376)]]
        self.assertTrue(self.route.at_entrance(Mock(), "实战锻炼"))
        self.nav.screen.read.side_effect = [[field("咖啡工坊", 735, 375)]]
        self.assertFalse(self.route.at_entrance(Mock(), "实战锻炼"))

    def test_weekly_counter_must_be_remaining_claims(self):
        self.assertEqual(read_weekly_remaining([field("本周可收取奖励次数：3/3", 99, 78)]), 3)
        self.assertEqual(read_weekly_remaining([field("本周可收取奖励次数：0/3", 99, 78)]), 0)
        self.assertEqual(read_weekly_remaining([field("本周剩余收取奖励次数：0/3", 476, 361)]), 0)
        self.assertEqual(read_weekly_remaining([field("剩余领奖次数", 460, 360), field("2/3", 566, 361)]), 2)
        for word in ("本周累计领奖次数：3/3", "剩余高效作战次数：2/3", "0/3"):
            self.assertIsNone(read_weekly_remaining([field(word, 476, 361)]))
