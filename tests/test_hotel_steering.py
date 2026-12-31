import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.hotel_lab.dataset import Recording, Scene
from scripts.hotel_lab.guidance import replay_guidance
from scripts.hotel_lab.landmarks import find_bearing, match_signs, observe_context
from scripts.hotel_lab.motion import measure_background_change, sample_luminance
from scripts.hotel_lab.steering import Route, Step, assess_advance, plan_step, preview_steps, record_step


def portal(x, score=.85):
    return dict(score=score, point=[x, 340], box=[x - 45, 210, x + 45, 346],
                sill=[x - 40, 334, x + 40, 346])


def marker(x, label="随机事件"):
    return dict(point=[x, 175], label=label)


def observe(timestamp, detections=(), signs=(), objective="door", interaction=None, goal=""):
    row = dict(time_ms=timestamp, wing="窃语与秘辛", room=8, segment=1, objective=objective,
               file=str(timestamp), detections=detections, pan=0, background_change=0.)
    return observe_context(row, dict(signs=signs, interaction=interaction, goal=goal))


def still_sequence(length):
    return list(replay_guidance(observe(i * 250, [portal(640)]) for i in range(length)))


class LandmarkTest(unittest.TestCase):
    def test_one_sign_cannot_label_multiple_portals_or_override_misaligned_boxes(self):
        detections = [portal(500), portal(533), portal(990)]
        result = match_signs(detections, [marker(529), dict(marker(990), point=[990, 400])])
        self.assertEqual([d["label"] for d in result], [None, "随机事件", None])
        self.assertNotIn("label", detections[0])

    def test_direction_only_when_sill_is_absent_or_weak(self):
        weak = observe(0, [portal(770, .45)], [marker(770)])
        missing = observe(250, signs=[marker(770)])
        for row in replay_guidance([weak, missing]):
            self.assertIsNone(row["target"])
            self.assertEqual(plan_step(Route(0), row), Step("turn", 130))
        self.assertIsNone(find_bearing(missing, "战斗"))

    def test_interface_icons_are_not_openings(self):
        overlay = [dict(portal(x), point=[x, y]) for x, y in [(85, 36), (128, 600), (640, 670)]]
        self.assertEqual(observe(0, overlay)["detections"], [])

    def test_label_persists_across_ocr_loss_and_rejects_another_door(self):
        frames = [observe(0, [portal(600)], [marker(600)]), observe(250, [portal(620)]),
                  observe(500, [portal(630)], [marker(630, "战斗")])]
        first, second, last = replay_guidance(frames)
        self.assertEqual(second["target"]["label"], "随机事件")
        self.assertEqual(first["target"]["identity"], second["target"]["identity"])
        self.assertTrue(last["waiting"])
        self.assertIsNone(last["target"])
        self.assertIsNone(last["bearing"])

    def test_only_a_unique_reappearing_sign_can_relock_early(self):
        start = observe(0, [portal(330)], [marker(330)])
        moved = observe(250, [portal(800)], [marker(800)])
        self.assertEqual(list(replay_guidance([start, moved]))[-1]["target"]["x"], 800)
        for signs in ([], [marker(800), marker(1150)], [marker(800, "战斗")]):
            row = observe(250, [portal(800)], signs)
            self.assertIsNone(list(replay_guidance([start, row]))[-1]["target"])

    def test_only_exit_interaction_at_checkout_hands_off_for_settlement(self):
        end = "交互后结算本局"
        for objective, interaction, goal, action in (
            ("door", "退房离店", end, "handoff"), ("checkout", "退房离店", "", "handoff"),
            ("checkout", "领取奖励", end, "handoff"), ("checkout", "退房离店", end, "checkout"),
        ):
            frame = observe(0, [portal(640)], [marker(720, "退房离店")], objective, interaction, goal)
            row = next(replay_guidance([frame]))
            self.assertIsNone(row["target"])
            self.assertIsNone(row["bearing"])
            self.assertEqual(plan_step(Route(0, stalls=2), row), Step(action))


class SteeringTest(unittest.TestCase):
    def test_forward_requires_current_sill_aligned_with_player_path(self):
        row = still_sequence(1)[0]
        target = row["target"]
        self.assertEqual(plan_step(Route(0), row), Step("advance"))
        self.assertEqual(plan_step(Route(0), dict(row, target=None, waiting=True)), Step("hold"))
        crown = dict(target, sill=None, span=None)
        self.assertEqual(plan_step(Route(0), dict(row, target=crown)), Step("hold"))
        near = dict(target, sill=[420, 680], span=[340, 670, 500, 690])
        self.assertEqual(plan_step(Route(0), dict(row, target=near)), Step("advance"))
        narrow = dict(target, span=[632, 336, 648, 344])
        self.assertEqual(plan_step(Route(0), dict(row, target=narrow)), Step("back"))

    def test_motion_feedback_requires_a_fresh_stable_view_of_the_same_sill(self):
        first, second = still_sequence(2)
        for patch in (dict(room=9), dict(segment=2), dict(time_ms=800), dict(pan=32), dict(pan=None),
                      dict(background_change=None), dict(target=None),
                      dict(target=dict(second["target"], identity=(250, 1)))):
            self.assertEqual(assess_advance(first, dict(second, **patch)), "unknown")
        growing = dict(second, target=dict(second["target"], height=200), background_change=.6)
        self.assertEqual(assess_advance(first, growing), "approaching")
        self.assertEqual(record_step(Route(0, stalls=1, escapes=2), first, Step("advance"), growing), Route(0))

    def test_stationary_player_is_not_a_failed_command(self):
        frames = still_sequence(4)
        previews = list(preview_steps(frames))
        self.assertTrue(all(r["proposal"]["action"] == "advance" for r in previews))
        self.assertEqual(previews[1]["evidence"], "stationary")
        self.assertEqual(record_step(Route(0), frames[0], None, frames[1]), Route(0))
        self.assertEqual(record_step(Route(0), frames[0], Step("turn", 30), frames[1]).stalls, 0)

    def test_two_failed_advances_retreat_and_change_side_until_progress(self):
        frames = still_sequence(9)
        route = Route(0)
        for before, after, expected in zip(frames[:-1], frames[1:], (
            Step("advance"), Step("advance"), Step("back"), Step("sidestep", 1),
            Step("advance"), Step("advance"), Step("back"), Step("sidestep", -1),
        ), strict=True):
            step = plan_step(route, before)
            self.assertEqual(step, expected)
            route = record_step(route, before, step, after)
        self.assertEqual(route.escapes, 2)
        self.assertEqual(record_step(route, frames[-2], Step("advance"), dict(frames[-1], room=9)), Route(2000))

    def test_repeated_search_changes_viewpoint_but_clear_gate_takes_priority(self):
        row = still_sequence(1)[0]
        route = Route(0, searches=5)
        self.assertEqual(plan_step(route, dict(row, target=None)), Step("sidestep", 1))
        self.assertEqual(plan_step(route, row), Step("advance"))
        self.assertEqual(plan_step(route, dict(row, time_ms=60000)), Step("stop"))
        self.assertEqual(plan_step(Route(0, escapes=3), row), Step("stop"))

    def test_background_ignores_character_motion_and_rejects_textureless_views(self):
        first = np.random.default_rng(3).integers(0, 256, size=(720, 1280), dtype=np.uint8)
        second = first.copy()
        second[:, 270:560] = 0
        view = sample_luminance(first)
        self.assertEqual(measure_background_change(view, sample_luminance(second)), 0)
        self.assertGreater(measure_background_change(view, np.roll(view, 4, axis=1)), .9)
        self.assertIsNone(measure_background_change(np.zeros_like(view), view))

    @patch("scripts.hotel_lab.dataset.encode_sample", return_value=b"frame")
    def test_duplicate_probes_are_capped_per_segment_and_do_not_write_extra_images(self, encode):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "session"
            recording = Recording(folder)
            frame = np.random.default_rng(6).integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
            for i in range(12):
                room = 1 if i < 10 else 2
                recording.record(frame, Scene("辉煌岁月", room, "door"), i * 250)
            probes = [json.loads(line) for line in (folder / "motion.jsonl").read_text().splitlines()]
            self.assertEqual([p["segment"] for p in probes], [1] * 8 + [2])
            self.assertTrue(all(p["pan"] == 0 and p["background_change"] == 0 for p in probes))
            self.assertEqual(encode.call_count, 2)
            self.assertEqual(len(list(folder.glob("*.jpg"))), 2)
            self.assertEqual(len((folder / "frames.jsonl").read_text("utf8").splitlines()), 2)
