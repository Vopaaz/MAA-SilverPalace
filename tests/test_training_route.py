import unittest
from unittest.mock import Mock

from maa.define import OCRResult, Rect

from silverpalace.reward_navigation import RewardSearch
from silverpalace.training_route import TrainingRoute, find_travel, has_interaction
from silverpalace.training_pages import read_weekly_remaining


def field(word, x, y):
    return OCRResult(Rect(x - 16, y - 9, 32, 18), 0.99, word)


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

    def test_walk_only_while_target_is_in_front_and_stop_at_prompt(self):
        self.nav.screen.in_world.return_value = True
        self.nav.screen.read.side_effect = [[], self.site, self.prompt]
        self.route.approach("实战锻炼")
        self.nav.hold_key.assert_called_once_with(ord("W"), 0.3)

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

    def test_weekly_counter_must_be_remaining_claims(self):
        self.assertEqual(read_weekly_remaining([field("本周剩余收取奖励次数：0/3", 476, 361)]), 0)
        self.assertEqual(read_weekly_remaining([field("剩余领奖次数", 460, 360), field("2/3", 566, 361)]), 2)
        for word in ("本周累计领奖次数：3/3", "剩余高效作战次数：2/3", "0/3"):
            self.assertIsNone(read_weekly_remaining([field(word, 476, 361)]))
