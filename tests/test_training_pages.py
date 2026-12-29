import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import GameNavigator
from silverpalace.training_pages import DungeonEntry, TrainingPages, find_card, read_target
from silverpalace.vision import Screen
from silverpalace.windows import TARGET_SIZE, Window


def label(text, x, y, score=0.99):
    width = len(text) * 16
    return OCRResult(Rect(x - width // 2, y - 10, width, 20), score, text)


def goal_header():
    return [label("培养还需获取资源", 430, 210), label("更换培养目标", 980, 553)]


def goal_row(name="护卫的刚韧", y=297, cost=30):
    return [label(name, 445, y), label(str(cost), 913, y), label("前往", 1015, y)]


def daily_card():
    return [label("实战锻炼", 564, 214), label("30", 495, 303), label("前往", 579, 304)]


class TrainingRecognitionTest(unittest.TestCase):
    def test_different_layouts_resolve_the_matching_button(self):
        cases = (
            ("实战锻炼", daily_card(), (579, 304)),
            ("资金筹集", [label("资金筹集", 1072, 216), label("30", 1001, 304), label("前往", 1085, 305)], (1085, 305)),
            ("纯化实验", [label("纯化实验", 1071, 352), label("30", 1000, 444), label("前往", 1081, 443)], (1081, 443)),
            ("狼王的狩猎", [label("狼王的狩猎", 410, 215), label("30", 493, 214), label("前往", 448, 557)], (448, 557)),
            ("告别与焚毁", [label("告别与焚毁", 597, 214), label("60", 681, 213), label("前往", 636, 557)], (636, 557)),
        )
        for dungeon, fields, point in cases:
            with self.subTest(dungeon=dungeon):
                self.assertEqual(find_card(fields, dungeon), DungeonEntry(dungeon, point))

    def test_recognizes_joined_caption_only_when_covering_the_right_card(self):
        title = label("英雄的道路", 558, 215)
        merged = OCRResult(Rect(434, 292, 162, 26), 0.99, "30前往")
        self.assertEqual(find_card([title, merged], title.text), DungeonEntry(title.text, (579, 306)))
        wrong = OCRResult(Rect(688, 292, 162, 26), 0.99, "30前往")
        self.assertIsNone(find_card([title, wrong], title.text))

    def test_hover_separates_energy_icon_and_amount(self):
        title = label("实战锻炼", 565, 215)
        fields = [title, label("30", 514, 306), label("前往", 579, 306)]
        self.assertEqual(find_card(fields, title.text), DungeonEntry(title.text, (579, 306)))

    def test_does_not_use_neighboring_price_or_button(self):
        title, price, button = daily_card()
        for fields in (
            [title, price, label("前往", 831, 304)],
            [title, label("60", 495, 303), button],
            [title, price, label("前往", 579, 304, 0.5)],
            [title, price, label("购买", 579, 304)],
            [label("实战锻炼", 564, 214, 0.5), price, button],
        ):
            self.assertIsNone(find_card(fields, title.text))

    def test_partial_last_row_has_no_actionable_button(self):
        fields = [label("腐化实验", 566, 491), label("30", 493, 580), label("前往", 579, 580)]
        self.assertIsNone(find_card(fields, "腐化实验"))

    def test_goal_uses_first_row_even_for_weekly_dungeon(self):
        fields = goal_header() + goal_row(y=395) + goal_row("永恒与瞬息", 297, 60)
        self.assertEqual(read_target(fields), DungeonEntry("永恒与瞬息", (1015, 297)))

    def test_goal_does_not_skip_an_unrecognized_first_row(self):
        fields = goal_header() + goal_row("未知副本") + goal_row(y=395)
        self.assertIsNone(read_target(fields))
        self.assertIsNone(read_target(goal_row()))
        self.assertIsNone(read_target(goal_header()))
        self.assertIsNone(read_target(goal_header() + goal_row("告别与焚毁", cost=30)))

    def test_overworld_materials_do_not_block_later_training_rows(self):
        fields = goal_header() + [label("大世界击败【狼人】类敌人后获取", 497, 297), label("前往", 1016, 298)]
        self.assertIs(read_target(fields), False)
        for dungeon, cost in (("英雄的道路", 30), ("永恒与瞬息", 60)):
            self.assertEqual(read_target(fields + goal_row(dungeon, 429, cost)), DungeonEntry(dungeon, (1015, 429)))
        self.assertIsNone(read_target(fields + goal_row("英雄的道路", 429, 60)))
        self.assertIsNone(read_target(fields + goal_row("未知副本", 429, 30)))

    def test_only_explicit_empty_goal_counts_as_complete(self):
        self.assertIs(read_target(goal_header() + [label("培养目标已达成", 630, 300)]), False)
        self.assertIsNone(read_target([label("培养目标已达成", 630, 300)]))


class TrainingPagesTest(unittest.TestCase):
    def setUp(self):
        window = Mock(spec=Window)
        window.client_size.return_value = TARGET_SIZE
        self.screen = Mock(spec=Screen, window=window)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen.capture.return_value = self.image
        self.navigator = GameNavigator(self.screen, Mock())
        self.pages = TrainingPages(self.navigator, Mock())
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))
        self.header = [label("待办事项", 96, 31), label("历练", 89, 51)]
        self.categories = [
            label("培养目标", 233, 215), label("日常筹备", 233, 280), label("潜质探索", 233, 345),
            label("行装整顿", 233, 410), label("手法积累", 233, 475), label("重案回顾", 233, 540),
        ]
        self.regions = {
            (10, 10, 250, 65): self.header,
            (115, 183, 255, 418): self.categories,
            (0, 0, 1280, 660): daily_card(),
            (355, 190, 770, 390): goal_header() + goal_row(),
            (1000, 10, 145, 55): [label("188/240", 1078, 36)],
        }
        self.screen.read.side_effect = lambda image, region, **kwargs: self.regions.get(region, [])

    def test_settlement_closes_matching_preview_without_entering_again(self):
        self.screen.in_world.return_value = False
        self.regions[(10, 10, 250, 65)] = []
        self.regions[(0, 0, 1280, 685)] = [
            label("告别与焚毁", 100, 45), label("本周可收取奖励次数：2/3", 105, 80),
            label("奖励预览：", 1000, 520), label("进入历练", 1112, 658),
        ]
        self.screen.press_escape.side_effect = lambda: setattr(self.screen.in_world, "return_value", True)
        self.pages.return_after_settlement("告别与焚毁")
        self.screen.press_escape.assert_called_once()
        self.screen.click.assert_not_called()

    def test_settlement_waits_for_world_without_dismissing_unknown_dialogs(self):
        self.screen.in_world.side_effect = [False, True, True, True]
        self.regions[(10, 10, 250, 65)] = []
        self.regions[(0, 0, 1280, 685)] = [label("进入历练", 1112, 658), label("确认", 640, 658)]
        self.pages.return_after_settlement("资金筹集")
        self.screen.press_escape.assert_not_called()
        self.screen.click.assert_not_called()

    def test_energy_requires_unique_confident_amount(self):
        for text, expected in (("0/240", 0), ("188/240+", 188), ("60 / 240", 60), ("3/3", None), ("88", None)):
            self.regions[(1000, 10, 145, 55)] = [label(text, 1078, 36)]
            self.assertEqual(self.pages.read_energy(self.image), expected)
        self.regions[(1000, 10, 145, 55)] = [label("188/240", 1078, 36, 0.5)]
        self.assertIsNone(self.pages.read_energy(self.image))
        self.regions[(1000, 10, 145, 55)] = [label("188/240", 1078, 36), label("60/240", 1058, 36)]
        self.assertIsNone(self.pages.read_energy(self.image))

    def test_energy_ignores_only_a_trailing_add_icon(self):
        region = (1000, 10, 145, 55)
        self.regions[region] = [
            OCRResult(Rect(1052, 28, 61, 23), 0.934, "65/240("),
            OCRResult(Rect(1110, 36, 13, 7), 0.495, "工"),
        ]
        self.assertEqual(self.pages.read_energy(self.image), 65)
        for text in ("6(/240", "65/240(1", "65/2400", "65/240+30", "65/300(", "265/240(", "65/240购买"):
            with self.subTest(text=text):
                self.regions[region] = [label(text, 1078, 36)]
                self.assertIsNone(self.pages.read_energy(self.image))

    def test_interrupted_lineup_returns_through_preview_without_starting(self):
        lineup = [label("搭档", 90, 42), label("快速编队", 918, 659), label("开始战斗", 1143, 658)]
        preview = [label("告别与焚毁", 108, 42), label("奖励预览：", 1000, 522), label("进入历练", 1112, 658)]
        self.screen.in_world.return_value = False
        self.screen.read.side_effect = [lineup, preview, preview, self.header, self.header]
        self.pages.open()
        self.assertEqual(self.screen.press_escape.call_count, 2)
        self.screen.click.assert_not_called()
        self.screen.open_to_do_list.assert_not_called()

    def test_already_open_tab_does_not_press_f2(self):
        self.pages.open()
        self.screen.open_to_do_list.assert_not_called()
        self.screen.click.assert_not_called()

    def test_open_from_world_checks_neighbor_and_recognizes_text_without_icon(self):
        roaming = [label("待办事项", 96, 31), label("城中漫游", 105, 51)]
        tabs = [label("城中漫游", 249, 159), label("假想实验", 812, 158)]
        caption = [label("历练", 457, 158)]
        self.screen.read.side_effect = [
            [], [], roaming, tabs, caption, roaming, roaming, tabs, caption, self.header,
        ]
        self.screen.in_world.return_value = True
        self.pages.open()
        self.screen.open_to_do_list.assert_called_once()
        self.screen.click.assert_called_once_with((457, 158))

    def test_ambiguous_menu_cannot_open_tab_or_category(self):
        self.regions[(135, 125, 990, 58)] = [label("城中漫游", 249, 159)]
        self.regions[(435, 144, 45, 28)] = [label("历练", 457, 158)]
        self.assertIsNone(self.pages.find_tab(self.image))
        self.regions[(115, 183, 255, 418)] = [label("日常筹备", 233, 280)]
        with self.assertRaises(TimeoutError):
            self.pages.select_dungeon("实战锻炼")
        self.screen.click.assert_not_called()

    def test_unrecognized_screen_never_receives_shortcut(self):
        self.regions.clear()
        self.screen.in_world.return_value = False
        with self.assertRaises(TimeoutError):
            self.pages.open()
        self.screen.open_to_do_list.assert_not_called()
        self.screen.click.assert_not_called()

    def test_selection_does_not_press_go_until_requested(self):
        self.assertEqual(self.pages.select_dungeon("实战锻炼"), "实战锻炼")
        self.screen.click.assert_called_once_with((233, 280))
        self.pages.go_to("实战锻炼")
        with self.assertRaises(RuntimeError):
            self.pages.go_to("实战锻炼")
        self.assertEqual(self.screen.click.call_args_list, [call((233, 280)), call((579, 304))])

    def test_changed_goal_before_click_is_not_used(self):
        self.assertEqual(self.pages.select_dungeon(None), "护卫的刚韧")
        self.regions[(355, 190, 770, 390)] = goal_header() + goal_row("实战锻炼")
        with self.assertRaises(RuntimeError):
            self.pages.go_to("护卫的刚韧")
        self.screen.click.assert_called_once_with((233, 215))

    def test_no_target_remaining_is_a_normal_skip(self):
        self.regions[(355, 190, 770, 390)] = [label("更换培养目标", 980, 553), label("培养目标已达成", 635, 302)]
        self.assertIsNone(self.pages.select_dungeon(None))
        self.screen.click.assert_called_once_with((233, 215))

    def test_weekly_limit_in_goal_skips_fixed_and_followed_cases(self):
        counter = label("本周剩余收取奖励次数：0/3", 471, 361)
        self.regions[(355, 190, 770, 390)] = goal_header() + goal_row("永恒与瞬息", cost=60) + [counter]
        for dungeon in (None, "告别与焚毁"):
            self.assertIsNone(self.pages.select_dungeon(dungeon))
        self.assertEqual(self.screen.click.call_args_list, [call((233, 215))] * 2)

    def test_weekly_dungeon_requires_sixty_energy(self):
        self.regions[(355, 190, 770, 390)] = goal_header() + goal_row("永恒与瞬息", cost=60)
        self.assertEqual(self.pages.select_dungeon(None), "永恒与瞬息")
        self.regions[(1000, 10, 145, 55)] = [label("59/240", 1078, 36)]
        with self.assertRaises(RuntimeError):
            self.pages.go_to("永恒与瞬息")
        self.screen.click.assert_called_once_with((233, 215))

    def test_scroll_rechecks_category_and_requires_fully_visible_card(self):
        self.regions[(0, 0, 1280, 660)] = [
            label("燃烧实验", 566, 214), label("重力实验", 566, 351), label("腐化实验", 566, 491),
        ]
        with self.assertRaises(TimeoutError):
            self.pages.select_dungeon("腐化实验")
        self.screen.swipe.assert_called_once()
        self.screen.click.assert_called_once_with((233, 345))

    def test_no_scroll_when_category_is_not_verified(self):
        self.pages.scroll_to_card("异国的挑战")
        self.screen.swipe.assert_not_called()
