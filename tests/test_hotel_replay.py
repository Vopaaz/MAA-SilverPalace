import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.hotel_lab.guidance import (
    combine_exit, measure_guidance, merge_exit_replays, replay_guidance, verify_checkout_models,
)
from scripts.hotel_lab.metrics import select_framework_boxes, select_pairs
from scripts.hotel_lab.motion import measure_pan, sample_luminance
from scripts.hotel_lab.pairing import pair_boxes
from scripts.hotel_lab.replay import Observation, measure_tracking, replay_scenes, update_tracks


def candidate(x, score=.8):
    return dict(score=score, sill_score=score + .00001, point=[x, 105],
                box=[x - 30, 10, x + 30, 110], sill=[x - 26, 100, x + 26, 110])


def scene(timestamp, room, *positions):
    return dict(time_ms=timestamp, segment=1, room=room, wing="摩登时代", objective="door",
                detections=[candidate(x) for x in positions])


class HotelReplayTest(unittest.TestCase):
    def test_framework_pairing_needs_no_model_indices_or_order(self):
        boxes = [(1, [90, 100, 110, 110], .80002), (0, [670, 10, 730, 110], .8),
                 (1, [690, 100, 710, 110], .80002), (0, [70, 10, 130, 110], .8),
                 (1, [300, 100, 320, 110], .30007)]
        for order in (boxes, list(reversed(boxes))):
            pairs = pair_boxes(order)
            self.assertEqual(sorted((p["box"][0], p["point"][0]) for p in pairs), [(70, 100), (670, 700)])
        self.assertEqual(pair_boxes([boxes[1], boxes[-1]]), [])

    def test_pan_estimate_follows_background_and_rejects_ambiguous_frames(self):
        random = np.random.default_rng(12)
        frame = random.integers(0, 256, size=(720, 1280), dtype=np.uint8)
        view = sample_luminance(frame)
        self.assertEqual(measure_pan(view, view), 0)
        for shift in (400, -240):
            moved = np.roll(frame, shift, axis=1)
            moved[220:650, 260:540] = frame[220:650, 260:540]
            self.assertEqual(measure_pan(view, sample_luminance(moved)), shift)
        self.assertIsNone(measure_pan(view, np.zeros_like(view)))

    def test_camera_pan_keeps_target_when_scores_change_and_ignores_ghosts(self):
        frames = [dict(scene(0, 1, 200, 650), file="start"), dict(scene(240, 1, 1010), file="gap", pan=360),
                  dict(scene(500, None, 1020), file="next", pan=10,
                       detections=[candidate(1020, .94), candidate(570, .48)]),
                  dict(scene(1500, 1, 1020), file="expired")]
        first, hidden, next_frame, expired = replay_guidance(frames)
        self.assertTrue(hidden["waiting"])
        self.assertIsNone(hidden["target"])
        self.assertEqual(next_frame["target"]["identity"], first["target"]["identity"])
        self.assertEqual(next_frame["target"]["x"], 570)
        self.assertEqual(expired["target"]["x"], 1020)

    def test_claim_gap_and_room_change_reset_tracking(self):
        frames = [dict(scene(0, 12, 640), file="first", objective="checkout"),
                  dict(scene(250, 12), segment=2, file="second", objective="checkout",
                       detections=[candidate(640, .4)])]
        first, second = replay_guidance(frames)
        self.assertIsNotNone(first["target"])
        self.assertFalse(second["waiting"])
        self.assertIsNone(second["target"])

    def test_crown_only_provides_a_bearing_and_disagreeing_strong_models_abstain(self):
        base, crown = candidate(280), candidate(900)
        self.assertEqual(combine_exit([base], [crown]), [])
        self.assertEqual(combine_exit([], []), [])
        self.assertEqual(combine_exit([base], [candidate(281)])[0]["source"], "both")
        frame = dict(scene(0, 12), file="exit", objective="checkout", detections=combine_exit([], [crown]))
        result = list(replay_guidance([frame]))
        self.assertIsNone(result[0]["target"]["sill"])
        scores = measure_guidance(result, {"exit": [crown]})
        self.assertEqual(scores["aligned"], 1)
        self.assertEqual(scores["sills"], 0)
        self.assertNotIn("source", crown)

    def test_exit_fusion_rejects_misaligned_or_non_checkout_sequences(self):
        row = dict(scene(0, 12), file="first", objective="checkout")
        for invalid in ([], [dict(row, objective="door")], [dict(row, file="other")], [dict(row, time_ms=1)]):
            with self.assertRaises(ValueError):
                list(merge_exit_replays([row], invalid))

    def test_both_models_must_exclude_the_validation_run_and_its_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            folders = [Path(directory) / name for name in ("sill", "crown")]
            validation = [dict(group="new", digest="test")]
            for folder in folders:
                folder.mkdir()
                split = dict(parameters=dict(objective="checkout", architecture=folder.name + "-v2"),
                             train=[dict(group="old", digest="other")])
                (folder / "split.json").write_text(json.dumps(split), "utf8")
            verify_checkout_models(*folders, "new", validation)
            for item in (dict(group="new", digest="other"), dict(group="old", digest="test")):
                (folders[1] / "split.json").write_text(json.dumps(dict(split, train=[item])), "utf8")
                with self.assertRaises(ValueError):
                    verify_checkout_models(*folders, "new", validation)

    def test_sill_survives_inside_portal_and_duplicate_drops_as_in_framework(self):
        first, second = candidate(100), candidate(700)
        detections = [first, candidate(101, .45), second]
        boxes = select_framework_boxes(detections)
        self.assertEqual(len(boxes), 4)
        self.assertEqual(select_pairs(detections, boxes), [first, second])

    def test_hidden_door_is_remembered_but_not_reported_as_visible(self):
        frames = [scene(0, 2, 300), scene(250, 2), scene(500, 2, 301), scene(1400, 2, 300)]
        self.assertEqual([row["confirmed"] for row in replay_scenes(frames)], [[], [], [[301, 105]], []])

    def test_missing_room_number_cannot_bridge_room_change(self):
        frames = [scene(0, 2, 300), scene(250, None, 300), scene(500, 3, 300)]
        self.assertEqual([row["confirmed"] for row in replay_scenes(frames)], [[], [[300, 105]], []])

    def test_repeated_predictions_are_counted_before_serialization(self):
        frames = [dict(scene(0, 2, 300), file="one"), dict(scene(250, 2, 300), file="two")]
        truth = {key: [candidate(300) | {"portal": [270, 10, 330, 110]}] for key in ("one", "two")}
        counts = measure_tracking(list(replay_scenes(frames)), truth)
        self.assertEqual(counts["single"]["hits"], 2)
        self.assertEqual(counts["repeated"]["hits"], 1)

    def test_matching_is_one_to_one_and_rejects_impossible_jump(self):
        history = [Observation(300, 105, 100, .9, 0), Observation(600, 105, 100, .9, 0)]
        current, hidden = update_tracks(history, [candidate(330), candidate(305), candidate(950)], 250)
        self.assertEqual([entry.length for entry in current], [1, 2, 1])
        self.assertEqual([entry.x for entry in hidden], [600])
        self.assertEqual(len(history), 2)
