import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.city_roaming import CityRoamingRewards, RoamingProgress, has_claimed_checkmark
from silverpalace.navigation import GameNavigator
from silverpalace.vision import Screen
from silverpalace.windows import TARGET_SIZE, Window


def field(text, box=(72, 22, 54, 19), score=0.99):
    return OCRResult(Rect(*box), score, text)


def reward_page(*claimed_rows):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in claimed_rows:
        for x in range(208, 229):
            stroke = y + 5 - round(abs(x - 215) * 0.9)
            image[stroke - 1:stroke + 2, x] = (190, 180, 170)
    return image


class CityRoamingTest(unittest.TestCase):
    def setUp(self):
        self.window = Mock(spec=Window)
        self.window.client_size.return_value = TARGET_SIZE
        self.screen = Mock(spec=Screen, window=self.window)
        self.image = reward_page()
        self.screen.capture.return_value = self.image
        self.screen.find_reward_notice.return_value = None
        self.navigator = GameNavigator(self.screen, Mock())
        self.task = CityRoamingRewards(self.navigator, Mock())
        self.enterContext(patch("silverpalace.navigation.monotonic", side_effect=count(step=0.5)))
        self.header = [field("待办事项"), field("城中漫游", (69, 40, 72, 22))]
        self.training = [field("待办事项"), field("历练")]
        self.steps = [field("130", (214, 520, 73, 46))]
        self.go = field("前往", (1005, 454, 46, 27))
        self.milestones = [
            field(str(level), (256, y - 10, 26, 20))
            for level, y in ((20, 458), (40, 400), (60, 343), (80, 285), (100, 228))
        ]

    def test_only_stable_tab_is_actionable(self):
        moving = field("城中漫游", (204, 132, 93, 22))
        stable = field("城中漫游", (231, 146, 65, 22))
        neighbor = field("假想实验")
        self.screen.read.side_effect = [
            self.training, [moving, neighbor], self.training, [stable], self.training, [stable, neighbor]
        ]
        self.assertIsNone(self.task.find_tab(self.image))
        self.assertIsNone(self.task.find_tab(self.image))
        self.assertEqual(self.task.find_tab(self.image), (249, 159))

    def test_training_tab_is_not_a_roaming_page(self):
        self.screen.read.return_value = self.training
        self.assertFalse(self.task.is_roaming(self.image))
        self.assertIsNone(self.task.read_progress(self.image))
        self.screen.click.assert_not_called()

    def test_open_from_world_and_switch_from_training(self):
        self.screen.in_world.return_value = True
        with patch.object(self.task, "find_tab", side_effect=[None, (249, 159), (249, 159)]):
            with patch.object(self.task, "is_roaming", side_effect=[False, False, True]):
                self.task.open_page()
        self.screen.open_to_do_list.assert_called_once()
        self.screen.click.assert_called_once_with((249, 159))

    def test_unknown_page_does_not_receive_f2(self):
        self.screen.in_world.return_value = False
        self.screen.read.return_value = []
        with self.assertRaises(TimeoutError):
            self.task.open_page()
        self.screen.open_to_do_list.assert_not_called()
        self.screen.click.assert_not_called()

    def test_resume_on_roaming_page_returns_to_world(self):
        self.screen.read.return_value = self.header
        with patch.object(self.task, "collect_rewards") as collect, patch.object(self.navigator, "return_to_world") as leave:
            self.task.collect()
        collect.assert_called_once()
        leave.assert_called_once_with(self.task.is_roaming)
        self.screen.open_to_do_list.assert_not_called()
        self.screen.click.assert_not_called()

    def test_topmost_claim_button_is_selected_even_when_ocr_is_unordered(self):
        buttons = [field("领取", (1004, 341, 47, 29)), field("领取", (1005, 230, 46, 26)), self.go]
        self.screen.read.side_effect = [self.header, self.steps, buttons]
        self.assertEqual(self.task.read_progress(self.image), RoamingProgress(130, (1028, 243)))

    def test_rejects_ambiguous_claim_or_unknown_status(self):
        for buttons in (
            [], [field("购买")], [field("领取", (1005, 230, 46, 26), 0.5), self.go],
            [field("领取", (991, 159, 46, 26))], [field("前往领取")],
        ):
            self.screen.read.side_effect = [self.header, self.steps, buttons]
            self.assertIsNone(self.task.read_progress(self.image))
        self.screen.click.assert_not_called()

    def test_animation_or_uncertain_total_is_not_a_milestone(self):
        for text, score in (("152", 1), ("1/1", 1), ("20", 0.6)):
            self.screen.read.return_value = [field(text, (214, 520, 73, 46), score)]
            self.assertIsNone(self.task.read_steps(self.image))

    def test_one_click_claims_multiple_rows_before_checking_milestones(self):
        before = RoamingProgress(130, (1028, 243))
        after = RoamingProgress(190, None)
        sequence = [before, before, before, None, RoamingProgress(150, None), after, after]
        with patch.object(self.task, "read_progress", side_effect=sequence):
            with patch.object(self.task, "collect_milestones") as collect:
                self.task.collect_rewards()
        self.screen.click.assert_called_once_with((1028, 243))
        collect.assert_called_once_with(190)

    def test_claim_replaced_by_go_on_hover_does_not_click(self):
        before = RoamingProgress(130, (1028, 243))
        with patch.object(self.task, "read_progress", side_effect=[before, before, RoamingProgress(130, None)]):
            with self.assertRaises(RuntimeError):
                self.task.collect_rewards()
        self.screen.click.assert_not_called()

    def test_stuck_claim_is_not_repeated(self):
        with patch.object(self.task, "read_progress", return_value=RoamingProgress(20, (1028, 243))):
            with self.assertRaises(TimeoutError):
                self.task.collect_rewards()
        self.screen.click.assert_called_once_with((1028, 243))

    def test_all_claimed_with_steps_above_100_skips_both_sides(self):
        self.screen.capture.return_value = reward_page(458, 400, 343, 285, 228)
        self.screen.read.side_effect = [self.header, self.steps, [self.go]] * 2 + [self.header, self.steps, self.milestones]
        self.task.collect_rewards()
        self.screen.click.assert_not_called()

    def test_only_unlocked_unchecked_levels_are_pending(self):
        self.screen.read.side_effect = [self.header, [field("50", (240, 520, 43, 46))], self.milestones]
        self.assertEqual(self.task.read_pending_rewards(reward_page(458), 50), {40})
        self.assertFalse(has_claimed_checkmark(np.full_like(self.image, 255), 458))

    def test_missing_milestone_marker_does_not_allow_click(self):
        self.screen.read.side_effect = [self.header, self.steps, self.milestones[1:]]
        self.assertIsNone(self.task.read_pending_rewards(self.image, 130))
        self.screen.click.assert_not_called()

    def test_no_right_claim_still_collects_left_and_rechecks_all_levels(self):
        pending = frozenset({20, 40})
        with patch.object(self.task, "wait_for_progress", return_value=RoamingProgress(40, None)):
            with patch.object(self.task, "read_pending_rewards", side_effect=[pending, pending, frozenset()]):
                self.task.collect_rewards()
        self.screen.click.assert_called_once_with((219, 458))

    def test_notice_closed_only_after_rechecking_and_then_next_available_level(self):
        both = frozenset({20, 40})
        second = frozenset({40})
        self.screen.find_reward_notice.side_effect = [(639, 659), (639, 659), None, None]
        with patch.object(self.task, "read_pending_rewards", side_effect=[both, both, second, second, frozenset()]):
            self.task.collect_milestones(40)
        self.assertEqual(self.screen.click.call_args_list, [call((219, 458)), call((639, 659)), call((219, 400))])

    def test_unconfirmed_milestone_never_advances_or_clicks_again(self):
        with patch.object(self.task, "read_pending_rewards", return_value=frozenset({20, 40})):
            with self.assertRaises(TimeoutError):
                self.task.collect_milestones(40)
        self.screen.click.assert_called_once_with((219, 458))
        self.screen.press_escape.assert_not_called()
