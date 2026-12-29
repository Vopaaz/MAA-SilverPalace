import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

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


def make_distant_beam_frame(x, scale):
    image = make_beam_frame()
    image[np.all(image == 95, axis=2)] = (72, 76, 135)
    rows = np.clip(np.rint((np.arange(720) - 331) / scale + 280).astype(int), 0, 719)
    columns = np.clip(np.rint((np.arange(1280) - x) / scale + 353).astype(int), 0, 1279)
    return image[rows[:, None], columns]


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

    def test_beam_can_reflect_a_warm_environment_without_confusing_fire(self):
        frame = make_beam_frame()
        frame[:, :, 2] = frame[:, :, 1] + 3
        self.assertTrue(beam(353).is_near(find_target(frame)))
        self.assertIsNone(find_target(frame[:, :, ::-1]))

    def test_distant_beam_stays_visible_against_warm_background_at_different_bearings(self):
        for x, scale in ((191, 0.85), (640, 0.55), (1020, 0.7)):
            with self.subTest(x=x, scale=scale):
                image = make_distant_beam_frame(x, scale)
                target = find_target(image)
                self.assertFalse(target.is_marker)
                self.assertAlmostEqual(target.point[0], x, delta=3)
                self.assertIsNone(find_target(image[:, :, ::-1]))
                image[310:326] = image[337:354] = (72, 76, 135)
                self.assertIsNone(find_target(image))

    def test_approaching_beam_keeps_its_bearing_without_a_chest_marker(self):
        for scale in (2, 4):
            frame = make_beam_frame()
            crop = frame[220:340, 273:433]
            enlarged = crop.repeat(scale, axis=0).repeat(scale, axis=1)
            frame[:] = 95
            frame[340 - 60 * scale:340 + 60 * scale, 660 - 80 * scale:660 + 80 * scale] = enlarged
            target = find_target(frame)
            self.assertFalse(target.is_marker)
            self.assertAlmostEqual(target.point[0], 660, delta=6)

    def test_clipped_beam_is_followed_only_near_the_tracked_direction(self):
        image = make_beam_frame()
        rows = np.rint((np.arange(720) - 95) / 5 + 280).astype(int)
        columns = np.rint((np.arange(1280) - 640) / 5 + 353).astype(int)
        close = image[rows[:, None], columns]
        self.assertIsNone(find_target(close))
        self.assertIsNone(find_target(close, 280))
        tracked = find_target(close, 620)
        self.assertAlmostEqual(tracked.point[0], 640, delta=6)
        self.assertGreater(tracked.width, find_target(image).width)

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

    def test_occluded_beam_is_reacquired_near_last_bearing_before_walking(self):
        visible = make_distant_beam_frame(236, 1)
        hidden = np.full_like(visible, 85)
        centered = make_distant_beam_frame(614, 0.7)
        self.nav.capture.side_effect = [visible, visible, hidden, hidden, hidden, centered, centered, centered]
        self.assertEqual(self.search.search(Mock(side_effect=[None] * 7 + ["prompt"])), "prompt")
        turns = [action.args[0] for action in self.nav.turn_camera.call_args_list]
        self.assertEqual(len(turns), 2)
        self.assertLess(turns[0], turns[1])
        self.assertLess(turns[1], 0)
        self.nav.hold_key.assert_called_once_with(ord("W"), 0.55)

    def test_large_camera_response_updates_tracking_from_full_screen(self):
        side = make_distant_beam_frame(236, 1)
        centered = make_distant_beam_frame(627, 0.7)
        self.nav.capture.side_effect = [side, side, *([centered] * 5)]
        self.assertEqual(self.search.search(Mock(side_effect=[None] * 6 + ["prompt"])), "prompt")
        self.nav.turn_camera.assert_called_once()
        self.nav.hold_key.assert_called_once_with(ord("W"), 0.55)

    def test_lost_beam_never_causes_blind_forward_steps(self):
        for x in (220, 1050):
            with self.subTest(x=x):
                aim = CameraAim()
                first = aim.turn_toward(beam(x))
                corrections = [aim.continue_toward_center() for _ in range(5)]
                self.assertGreater(first * corrections[0], 0)
                self.assertEqual(corrections[-1], 0)
                self.assertLessEqual(abs((first + sum(corrections)) * aim.pixels_per_unit), abs(x - 640) + 1)
        with self.assertRaises(TimeoutError):
            self.approach(beam(220), beam(220), *([None] * 40))
        self.nav.hold_key.assert_not_called()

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

    def test_beam_growth_allows_more_steps_and_slows_down_near_the_prompt(self):
        targets = [RewardTarget((588, 175), False, width)
                   for width in (72, 86, 110, 137, 169, 192, 234, 285)]
        self.assertEqual(self.approach(*(target for target in targets for _ in range(2))), "prompt")
        self.assertEqual(self.nav.hold_key.call_count, 8)
        self.nav.hold_key.assert_called_with(ord("W"), 0.36)
        self.nav.turn_camera.assert_not_called()

    def test_repeated_beam_without_growth_stops_even_with_small_changes(self):
        with self.assertRaises(TimeoutError):
            self.approach(*(RewardTarget((640, 300), False, 120 + i % 5) for i in range(15)))
        self.assertEqual(self.nav.hold_key.call_count, 5)
        self.nav.press_key.assert_not_called()

    def test_lost_world_stops_all_input(self):
        self.nav.screen.in_world.return_value = False
        with self.assertRaisesRegex(RuntimeError, "停止移动"):
            self.approach(*([marker(640)] * 4))
        self.nav.hold_key.assert_not_called()
        self.nav.turn_camera.assert_not_called()

    def test_cleared_instance_has_no_world_wheel_and_still_requires_a_target(self):
        self.nav.screen.in_world.return_value = False
        objective = OCRResult(Rect(52, 171, 57, 17), 0.98, "历练完成")
        self.nav.screen.read.return_value = [objective]
        self.nav.wait_for.side_effect = lambda identify, *_: self.assertTrue(identify(self.nav.capture()))
        with patch("silverpalace.reward_navigation.find_target", side_effect=[None, beam(642), beam(640)]):
            self.assertEqual(self.search.search(Mock(side_effect=[None] * 4 + ["prompt"])), "prompt")
        self.nav.hold_key.assert_called_once_with(ord("W"), 0.55)

    def test_in_progress_objective_never_allows_reward_navigation(self):
        self.nav.screen.in_world.return_value = False
        self.nav.screen.read.return_value = [OCRResult(Rect(52, 171, 57, 17), 0.99, "历练未完成")]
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
