from collections import Counter


def measure_overlap(first, second):
    left, top, right, bottom = first
    x1, y1, x2, y2 = second
    return max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))


def measure_area(box):
    left, top, right, bottom = box
    return max(0, right - left) * max(0, bottom - top)


def select_framework_boxes(detections):
    boxes = [(index, key, item[key], item["score" if key == "box" else "sill_score"])
             for index, item in enumerate(detections) for key in ("box", "sill")]
    selected = []
    for candidate in sorted(boxes, key=lambda item: -item[3]):
        area = measure_area(candidate[2])
        if area and not any(measure_overlap(previous[2], candidate[2]) >= .7 * area for previous in selected):
            selected.append(candidate)
    return selected


def select_pairs(detections, selected):
    portals = {index for index, key, *_ in selected if key == "box"}
    sills = {index for index, key, *_ in selected if key == "sill"}
    paired = portals & sills
    return [detection for index, detection in enumerate(detections) if index in paired]


def measure_iou(first, second) -> float:
    overlap = measure_overlap(first, second)
    union = measure_area(first) + measure_area(second) - overlap
    return overlap / union if union else 0.


def hits_sill(detection: dict, door: dict) -> bool:
    left, top, right, bottom = door["sill"]
    x, y = detection["point"]
    return left <= x <= right and top - 8 <= y <= bottom + 8


def describe_door(door: dict) -> str:
    x1, y1, x2, y2 = door["portal"]
    if x2 - x1 < .25 * (y2 - y1):
        return "narrow"
    if y2 - y1 < 80:
        return "small"
    return "other"


def measure_frame(doors, detections) -> Counter:
    counts = Counter(frames=1, negatives=int(not doors), doors=len(doors), predictions=len(detections),
                     false_alarm_frames=int(not doors and bool(detections)))
    counts.update(describe_door(door) for door in doors)
    remaining = list(doors)
    for rank, detection in enumerate(sorted(detections, key=lambda item: -item["score"])):
        matched = next((door for door in remaining if hits_sill(detection, door)), None)
        if matched is None:
            continue
        remaining.remove(matched)
        counts["hits"] += 1
        counts["hits_" + describe_door(matched)] += 1
        counts["first_hits"] += int(rank == 0)
    remaining = list(doors)
    for detection in sorted(detections, key=lambda item: -item["score"]):
        if not remaining:
            break
        matched = max(remaining, key=lambda item: measure_iou(item["portal"], detection["box"]))
        if measure_iou(matched["portal"], detection["box"]) >= .5:
            counts["boxes_iou50"] += 1
            remaining.remove(matched)
    return counts


def summarize_frames(rows: list[dict], threshold: float) -> dict:
    counts = Counter()
    for row in rows:
        detections = [obj for obj in row["detections"] if obj["score"] >= threshold]
        counts.update(measure_frame(row["doors"], detections))
    return dict(counts)
