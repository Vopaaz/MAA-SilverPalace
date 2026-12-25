import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from silverpalace.reward_navigation import CameraAim, RewardSearch, RewardTarget, find_target


def marker(x, y=250):
    return RewardTarget((x, y), True)


def beam(x):
    return RewardTarget((x, 300), False)


def make_marker_frame(x, y):
    frame = np.full((720, 1280, 3), 74, dtype=np.uint8)
    for start, end, top, bottom in ((3, 7, -5, 1), (1, 9, 2, 4), (2, 9, 5, 7)):
        frame[y + top:y + bottom, x + start:x + end + 1] = 225
        frame[y + top:y + bottom, x - end:x - start + 1] = 225
    return frame


def make_beam_frame():
    frame = np.full((720, 1280, 3), 95, dtype=np.uint8)
    frame[241:320, 350:357] = (188, 163, 141)
    frame[278:282, 320:386] = (211, 194, 189)
    frame[275:286, 348:359] = (255, 251, 247)
    return frame


class RewardTargetTest(unittest.TestCase):
    def test_marker_needs_neither_arrow_nor_distance(self):
        for x, y in ((175, 308), (1103, 306), (647, 119), (600, 241), (490, 536), (65, 655), (1220, 59)):
            with self.subTest(x=x, y=y):
                self.assertEqual(find_target(make_marker_frame(x, y)), marker(x, y))

    def test_conflicting_markers_are_ambiguous(self):
        frame = np.maximum(make_marker_frame(270, 248), make_marker_frame(854, 320))
        self.assertIsNone(find_target(frame))

    def test_beam_requires_both_vertical_shaft_and_lateral_glow(self):
        frame = make_beam_frame()
        target = find_target(frame)
        self.assertTrue(beam(353).is_near(target))
        frame[241:275] = 95
        frame[286:320] = 95
        self.assertIsNone(find_target(frame))

    def test_turn_size_adapts_to_observed_response(self):
        aim = CameraAim()
        first = aim.turn_toward(marker(940))
        second = aim.turn_toward(marker(530))
        self.assertGreater(first, 0)
        self.assertLess(second, 0)
        self.assertLess(abs(second), abs(CameraAim().turn_toward(marker(530))))
        self.assertEqual(aim.turn_toward(marker(634)), 0)

    def test_centering_converges_with_different_sensitivities_and_clipped_markers(self):
        for sensitivity in (0.04, 0.06, 0.1, 0.2, 0.6, 1.2):
            for initial in (-1200, -400, -99, 165, 370, 1200):
                with self.subTest(sensitivity=sensitivity, initial=initial):
                    aim = CameraAim()
                    offset = initial
                    for _ in range(20):
                        observed = max(-450, min(450, round(offset)))
                        turn = aim.turn_toward(marker(640 + observed))
                        if not turn:
                            break
                        offset -= turn * sensitivity
                    self.assertLessEqual(abs(offset), 69)


class RewardSearchTest(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.nav.screen.in_world.return_value = True
        self.nav.screen.read.return_value = []
        self.search = RewardSearch(self.nav, Mock())

    def approach(self, *targets):
        identify = Mock(side_effect=[None] * len(targets) + ["prompt"])
        with patch("silverpalace.reward_navigation.find_target", side_effect=targets):
            return self.search.search(identify)

    def test_aim_is_recomputed_after_each_turn_and_step(self):
        page = self.approach(marker(175), marker(728), marker(650), marker(800), marker(630))
        self.assertEqual(page, "prompt")
        self.assertEqual([np.sign(c.args[0]) for c in self.nav.turn_camera.call_args_list], [-1, 1, 1])
        self.assertEqual(self.nav.hold_key.call_args_list, [call(ord("W"), 0.36)] * 2)

    def test_rotates_until_stable_beam_then_follows_marker(self):
        self.approach(None, None, None, beam(620), beam(410), beam(400), beam(647), beam(644), marker(620))
        self.assertEqual(self.nav.turn_camera.call_count, 2)
        self.assertEqual(self.nav.hold_key.call_args_list, [call(ord("W"), 0.55), call(ord("W"), 0.36)])

    def test_unconfirmed_light_or_bottom_edge_never_triggers_forward_movement(self):
        self.approach(beam(640), None, beam(640), marker(641, 550))
        self.nav.hold_key.assert_not_called()
        self.nav.turn_camera.assert_called_once()

    def test_no_target_scans_in_place_then_times_out(self):
        with self.assertRaises(TimeoutError):
            self.approach(*([None] * 30))
        self.assertGreater(self.nav.turn_camera.call_count, 0)
        self.nav.hold_key.assert_not_called()
        self.nav.press_key.assert_not_called()

    def test_repeated_beam_without_marker_stops_well_before_normal_step_limit(self):
        with self.assertRaises(TimeoutError):
            self.approach(*([beam(640)] * 15))
        self.assertEqual(self.nav.hold_key.call_count, 5)
        self.nav.press_key.assert_not_called()

    def test_lost_world_stops_all_input(self):
        self.nav.screen.in_world.return_value = False
        with self.assertRaisesRegex(RuntimeError, "停止移动"):
            self.approach(*([marker(640)] * 4))
        self.nav.hold_key.assert_not_called()
        self.nav.turn_camera.assert_not_called()

    def test_transient_hud_loss_waits_without_acting_on_uncertain_frames(self):
        self.nav.screen.in_world.side_effect = [False, True]
        self.approach(marker(640), marker(640))
        self.nav.hold_key.assert_called_once_with(ord("W"), 0.36)

    def test_stuck_approach_is_bounded_and_never_presses_interact(self):
        with self.assertRaises(TimeoutError):
            self.approach(*([marker(640)] * 20))
        self.assertLess(self.nav.hold_key.call_count, 20)
        self.nav.press_key.assert_not_called()
