import argparse
import json
from dataclasses import dataclass, replace
from math import hypot

from .corpus import DATA_ROOT, LAB, read_holdout, select_frames, write_json
from .metrics import summarize_frames
from .review import read_rows


@dataclass(frozen=True)
class Observation:
    x: float
    y: float
    height: float
    score: float
    time_ms: int
    length: int = 1
    identity: tuple[int, int] | None = None
    label: str | None = None


def observe(detection, timestamp):
    return Observation(*detection["point"], detection["box"][3] - detection["box"][1],
                       detection["score"], timestamp, label=detection.get("label"))


def match_cost(previous: Observation, current: Observation) -> float:
    if previous.label and current.label and previous.label != current.label:
        return float("inf")
    if not 0 < current.time_ms - previous.time_ms <= 750 or min(previous.height, current.height) <= 0:
        return float("inf")
    scale = max(previous.height, current.height)
    if scale > 2 * min(previous.height, current.height):
        return float("inf")
    return hypot((current.x - previous.x) / (90 + scale * .4), (current.y - previous.y) / (35 + scale * .25))


def associate(previous, current):
    candidates = sorted((match_cost(old, new), i, j) for i, old in enumerate(previous)
                        for j, new in enumerate(current))
    used = set()
    matches = {}
    for cost, i, j in candidates:
        if cost <= 1 and i not in used and j not in matches:
            matches[j] = previous[i]
            used.add(i)
    return matches


def update_tracks(previous, detections, timestamp):
    current = [observe(item, timestamp) for item in detections]
    matches = associate(previous, current)
    active = [replace(item, identity=matches[j].identity, length=matches[j].length + 1,
                      label=item.label or matches[j].label)
              if j in matches else replace(item, identity=(timestamp, j)) for j, item in enumerate(current)]
    hidden = [old for old in previous if old not in matches.values() and 0 < timestamp - old.time_ms <= 750]
    return active, hidden


def project_tracks(tracks, shift):
    if not shift:
        return tracks
    return [replace(track, x=track.x + shift) for track in tracks if 0 <= track.x + shift < 1280]


def replay_tracks(rows):
    tracks = []
    room = None
    segment = None
    for row in rows:
        key = row["wing"], row["segment"], row["objective"]
        if segment != key:
            tracks, room, segment = [], None, key
        if row["room"] is not None and room != row["room"]:
            tracks, room = [], row["room"]
        projected = project_tracks(tracks, row.get("pan"))
        active, hidden = update_tracks(projected, row["detections"], row["time_ms"])
        tracks = active + hidden
        confirmed = [item for item in active if item.length >= 2]
        yield dict(row, effective_room=room, confirmed=[[item.x, item.y] for item in confirmed]), active, hidden


def replay_scenes(rows):
    for row, _, _ in replay_tracks(rows):
        yield row


def replay_batch(folder, batch, holdout=None):
    from .evaluate import load_model, run_frame

    session = load_model(folder / "bundle" / "model" / "detect" / "door.onnx")
    split = json.loads((folder / "split.json").read_text("utf8"))
    objective = split["parameters"].get("objective", "door")
    frames = select_frames(read_rows(batch / "frames.jsonl"), objective, read_holdout(batch))
    if not frames:
        raise ValueError("该批次没有匹配当前模型目标的回放画面。")
    source = (dict(row, file=(batch / row["file"]).relative_to(DATA_ROOT).as_posix())
              for row in frames)
    rows = list(replay_scenes(run_frame(session, sample) for sample in source))
    write_json(folder / f"replay-{batch.name}.json", rows)
    compare_tracking(folder / "holdout" / holdout if holdout else folder, batch, rows)
    groups = sorted({(row["wing"], row["effective_room"]) for row in rows}, key=str)
    for wing, room in groups:
        group = [row for row in rows if (row["wing"], row["effective_room"]) == (wing, room)]
        print(wing, room, len(group), sum(bool(row["detections"]) for row in group),
              sum(bool(row["confirmed"]) for row in group))


def measure_tracking(rows, truth):
    sample = [dict(row, doors=truth[row["file"]]) for row in rows if row["file"] in truth]
    results = {}
    for name, minimum in (("single", .3), ("high_or_repeated", .7), ("repeated", float("inf"))):
        filtered = [dict(row, detections=[d for d in row["detections"]
                                          if d["score"] >= minimum or d["point"] in row["confirmed"]])
                    for row in sample]
        results[name] = summarize_frames(filtered, .3)
    return results


def compare_tracking(folder, batch, rows):
    validation = json.loads((folder / "validation.json").read_text("utf8"))
    truth = {item["file"]: item["doors"] for item in validation}
    report = measure_tracking(rows, truth)
    for condition in sorted({row["condition"] for row in rows if row.get("condition")}):
        selected = [row for row in rows if row.get("condition") == condition]
        report.setdefault("conditions", {})[condition] = measure_tracking(selected, truth)
    write_json(folder / f"tracking-{batch.name}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("batch")
    parser.add_argument("--holdout")
    args = parser.parse_args()
    replay_batch(LAB / args.name, DATA_ROOT / "sessions" / args.batch, args.holdout)
