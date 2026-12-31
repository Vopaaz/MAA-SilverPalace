import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.hotel_lab.corpus import (
    Sample, freeze_split, load_independent_group, read_verified_samples, select_frames, split_groups,
)
from scripts.hotel_lab.dataset import Recording, Scene
from scripts.hotel_lab.metrics import hits_sill, measure_frame, measure_iou


DOOR = {"portal": [40, 10, 80, 110], "sill": [45, 101, 64, 111]}


def make_sample(group="gold", digest="1"):
    return Sample("001.jpg", "辉煌岁月", 1, group, (DOOR,), digest)


class HotelCorpusTest(unittest.TestCase):
    def test_holdout_excludes_unaudited_segments_and_rejects_changed_counts(self):
        audit = {"segments": {"2": dict(count=1, objective="checkout", condition="after")}}
        frames = [dict(segment=1, objective="checkout"), dict(segment=2, objective="checkout")]
        self.assertEqual(select_frames(frames, "door", audit), [])
        self.assertEqual(select_frames(frames, "checkout", audit), [dict(frames[1], condition="after")])
        self.assertNotIn("condition", frames[1])
        for changed in (frames[:1], frames * 2, [dict(segment=2, objective="door")]):
            with self.assertRaises(ValueError):
                select_frames(changed, "checkout", audit)

    def test_held_out_session_never_joins_training_or_crosses_objectives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "independent"
            folder.mkdir()
            segments = {"1": dict(count=1, objective="checkout", condition="before")}
            audit = dict(group="fresh", segments=segments)
            frame = dict(file="exit.jpg", objective="checkout", wing="test", segment=1, room=12)
            label = dict(file=frame["file"], group="fresh", status="verified", doors=[DOOR])
            (folder / frame["file"]).write_bytes(b"checkout")
            (folder / "annotations.jsonl").write_text(json.dumps(label), "utf8")
            (folder / "frames.jsonl").write_text(json.dumps(frame), "utf8")
            (folder / "holdout.json").write_text(json.dumps(audit), "utf8")
            with patch("scripts.hotel_lab.corpus.DATA_ROOT", root):
                self.assertEqual(read_verified_samples(folder, "checkout", {"other"}), [])
                self.assertEqual(read_verified_samples(folder, "door", {"fresh"}), [])
                self.assertEqual(len(read_verified_samples(folder, "checkout", {"fresh"})), 1)
                mixed = dict(label, group="train")
                (folder / "annotations.jsonl").write_text(json.dumps(mixed), "utf8")
                with self.assertRaises(ValueError):
                    read_verified_samples(folder, "checkout", {"fresh"})

    def test_only_reviewed_door_scenes_contribute_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = [dict(file=f"{i}.jpg", room=3, wing="摩登时代", objective=objective)
                      for i, objective in enumerate(["door", "door", "checkout", "door", "door"])]
            annotations = [dict(file=f"{i}.jpg", status="draft" if i == 1 else "verified", group="test",
                                doors=[] if i == 3 else [DOOR]) for i in range(4)]
            for key, records in (("frames", frames), ("annotations", annotations)):
                (root / f"{key}.jsonl").write_text("\n".join(map(json.dumps, records)), "utf8")
            for frame in frames:
                (root / frame["file"]).write_bytes(frame["file"].encode())
            with patch("scripts.hotel_lab.corpus.DATA_ROOT", root):
                samples = read_verified_samples(root)
            self.assertEqual([item.file for item in samples], ["0.jpg", "3.jpg"])
            self.assertEqual(samples[1].doors, ())

    def test_split_never_mixes_groups_or_duplicate_images(self):
        first = make_sample()
        second = make_sample("next", "2")
        third = make_sample("next", "3")
        self.assertEqual(split_groups([first, second, third], {"next"}), ([first], [second, third]))
        with self.assertRaises(ValueError):
            split_groups([first, make_sample("next")], {"next"})
        for invalid in (set(), {"typo"}, {"gold"}):
            with self.assertRaises(ValueError):
                split_groups([first], invalid)

    def test_resume_requires_original_split_and_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            first, second = [make_sample()], [make_sample("next", "2")]
            freeze_split(folder, first, second, dict(seed=123))
            freeze_split(folder, first, second, dict(seed=123))
            with self.assertRaises(ValueError):
                freeze_split(folder, second, first, dict(seed=123))
            with self.assertRaises(ValueError):
                freeze_split(folder, first, second, dict(seed=1))

    @patch("scripts.hotel_lab.corpus.load_split")
    def test_new_run_cannot_reuse_a_training_group_or_relabel_an_old_image(self, load):
        original = [dict(group="gold", digest="1")]
        with self.assertRaises(ValueError):
            load_independent_group(original, "gold")
        load.return_value = [], [make_sample("new", "1")]
        with self.assertRaises(ValueError):
            load_independent_group(original, "new")
        load.return_value = [], [make_sample("new", "2")]
        self.assertEqual(load_independent_group(original, "new")[0]["digest"], "2")

    @patch("scripts.hotel_lab.dataset.encode_sample", return_value=b"test")
    def test_room_changes_survive_missing_counter_between_rooms(self, encode):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "session"
            recording = Recording(output)
            for index, room in enumerate([9, None, 9, None, 10]):
                frame = np.full((720, 1280, 3), 15 * index, np.uint8)
                recording.record(frame, Scene("摩登时代", room, "door"), index * 250)
            records = (output / "frames.jsonl").read_text("utf8").splitlines()
            self.assertEqual([json.loads(line)["segment"] for line in records], [1, 1, 1, 1, 2])

    def test_duplicate_predictions_count_once_and_point_is_scored_separately(self):
        correct = dict(score=.8, point=[55, 108], box=DOOR["portal"])
        wrong = dict(score=.9, point=[70, 108], box=DOOR["portal"])
        self.assertFalse(hits_sill(wrong, DOOR))
        self.assertFalse(hits_sill(dict(point=[50, 150]), DOOR))
        self.assertEqual(measure_iou(DOOR["portal"], [100, 100, 110, 111]), 0)
        counts = measure_frame([DOOR], [correct, wrong, correct])
        self.assertEqual(counts["hits"], 1)
        self.assertEqual(counts["first_hits"], 0)
        self.assertEqual(counts["boxes_iou50"], 1)
        self.assertEqual(counts["predictions"], 3)
        self.assertEqual(measure_frame([], [wrong])["false_alarm_frames"], 1)
