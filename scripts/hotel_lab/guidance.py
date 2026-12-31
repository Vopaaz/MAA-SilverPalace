import argparse
import json
from collections import Counter

from .corpus import LAB, write_json
from .landmarks import find_bearing, observe_context
from .metrics import hits_sill, measure_overlap
from .motion import estimate_motion
from .replay import replay_tracks
from .steering import preview_steps


def same_exit(base, crown):
    left, _, right, _ = crown["box"]
    return left <= base["point"][0] <= right and measure_overlap(base["box"], crown["box"]) > 0


def combine_exit(bases, crowns):
    matched = [(min(base["score"], crown["score"]), base, crown)
               for base in bases for crown in crowns if same_exit(base, crown)]
    if matched:
        _, base, crown = max(matched, key=lambda pair: pair[0])
        return [dict(base, source="both", score=max(base["score"], crown["score"]))]
    if not bases and not crowns:
        return []
    base = max(bases, key=lambda item: item["score"], default=None)
    crown = max(crowns, key=lambda item: item["score"], default=None)
    if base and crown and min(base["score"], crown["score"]) >= .7:
        return []
    if base and (not crown or base["score"] > crown["score"]):
        return [dict(base, source="sill")]
    return [dict(crown, source="crown")]


def merge_exit_replays(bases, crowns):
    fields = ("file", "time_ms", "wing", "room", "segment", "condition")
    for base, crown in zip(bases, crowns, strict=True):
        if base["objective"] != "checkout" or crown["objective"] != "checkout":
            raise ValueError("只有退房入口可以合并两种定位结果。")
        if any(base.get(key) != crown.get(key) for key in fields):
            raise ValueError("退房回放来自不同的帧。")
        yield dict(base, detections=combine_exit(base["detections"], crown["detections"]))


def select_target(row, active, missing, locked):
    choices = [(track, detection) for track, detection in zip(active, row["detections"], strict=True)
               if track.length >= 2 or track.score >= .7 or detection.get("source") == "both"]
    if missing:
        if not missing.label or not find_bearing(row, missing.label):
            return None
        choices = [(track, detection) for track, detection in choices if detection.get("label") == missing.label]
        return choices[0] if len(choices) == 1 else None
    return max(choices, key=lambda pair: (pair[0].identity == locked, bool(pair[1].get("label")), pair[0].score),
               default=None)


def describe_target(track, detection):
    source = detection.get("source", "sill")
    return dict(identity=track.identity, x=track.x, source=source, label=track.label, height=track.height,
                span=None if source == "crown" else detection["sill"],
                sill=None if source == "crown" else detection["point"])


def replay_guidance(rows):
    locked = None
    for row, active, hidden in replay_tracks(rows):
        previous = next((item for item in hidden if item.identity == locked), None)
        choice = select_target(row, active, previous, locked)
        bearing = None
        if choice:
            target = describe_target(*choice)
            locked = target["identity"]
        else:
            target = None
            if not previous or row.get("interaction"):
                locked = None
            bearing = find_bearing(row, previous.label if previous else None)
        yield dict(file=row["file"], time_ms=row["time_ms"], room=row["effective_room"], pan=row.get("pan"),
                   wing=row["wing"], objective=row["objective"], background_change=row.get("background_change"),
                   bearing=bearing, checkout=row.get("checkout", False), interaction=row.get("interaction"),
                   segment=row["segment"], condition=row.get("condition", "rooms"),
                   target=target, waiting=locked is not None and target is None)


def measure_guidance(rows, truth):
    counts = Counter(frames=0, visible=0, waiting=0, targets=0, aligned=0, false_alarms=0, sills=0, hits=0)
    for row in rows:
        if row["file"] not in truth:
            continue
        doors = truth[row["file"]]
        counts.update(frames=1, visible=int(bool(doors)), waiting=int(row["waiting"]))
        if row.get("checkout"):
            counts.update(checkout=1)
        if row.get("bearing"):
            counts.update(bearings=1)
        if target := row["target"]:
            aligned = any(door["sill"][0] <= target["x"] <= door["sill"][2] for door in doors)
            counts.update(targets=1, aligned=int(aligned), false_alarms=int(not doors))
            if point := target["sill"]:
                hit = any(hits_sill(dict(point=point), door) for door in doors)
                counts.update(sills=1, hits=int(hit))
                if row.get("proposal", {}).get("action") == "advance":
                    counts.update(advances=1, advance_hits=int(hit))
    return dict(counts)


def load_replay(folder, batch):
    return json.loads((folder / f"replay-{batch}.json").read_text("utf8"))


def verify_checkout_models(folder, crown, holdout, labels):
    validation_images = {item["digest"] for item in labels}
    for model, anchor in ((folder, "sill"), (crown, "crown")):
        split = json.loads((model / "split.json").read_text("utf8"))
        parameters = split["parameters"]
        if parameters.get("objective") != "checkout" or parameters["architecture"] != f"{anchor}-v2":
            raise ValueError("退房回放需要门槛和门顶两个对应的模型。")
        if any(item["group"] == holdout or item["digest"] in validation_images for item in split["train"]):
            raise ValueError("验证局曾用于训练，不能合并结果。")


def assess(folder, batch, holdout, crown=None, compensate=True, signs=False):
    report = folder / "holdout" / holdout
    labels = json.loads((report / "validation.json").read_text("utf8"))
    truth = {row["file"]: row["doors"] for row in labels}
    source = load_replay(folder, batch)
    objective = source[0]["objective"]
    if crown:
        verify_checkout_models(folder, crown, holdout, labels)
        source = merge_exit_replays(source, load_replay(crown, batch))
    if signs:
        context_dir = LAB / "signs" / batch
        contexts = json.loads((context_dir / f"{objective}.json").read_text("utf8"))
        source = [observe_context(row, contexts[row["file"]]) for row in source]
    guided = replay_guidance(estimate_motion(source) if compensate else source)
    rows = list(preview_steps(guided) if signs else guided)
    if not any(row["file"] in truth for row in rows):
        raise ValueError("验证组中没有当前批次的标注。")
    results = {condition: measure_guidance([row for row in rows if row["condition"] == condition], truth)
               for condition in sorted({row["condition"] for row in rows})}
    name = f"guidance-{batch}" + (f"-{crown.name}" if crown else "")
    if compensate:
        name += "-pan"
    if signs:
        name += "-signs"
    write_json(report / f"{name}.json", dict(scores=results, rows=rows))
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("batch")
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--crown")
    parser.add_argument("--no-pan", action="store_true")
    parser.add_argument("--signs", action="store_true")
    args = parser.parse_args()
    assess(LAB / args.name, args.batch, args.holdout, LAB / args.crown if args.crown else None,
           not args.no_pan, args.signs)
