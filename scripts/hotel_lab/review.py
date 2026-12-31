import json
from collections import Counter
from pathlib import Path

from .dataset import DATA_ROOT


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def validate_box(box: list[int]) -> bool:
    if len(box) != 4 or not all(isinstance(value, int) for value in box):
        return False
    left, top, right, bottom = box
    return 0 <= left < right <= 1280 and 0 <= top < bottom <= 720


def validate_annotation(row: dict) -> None:
    if row["status"] not in ("draft", "verified") or not row["group"]:
        raise ValueError(f"缺少有效的标注状态或分组 {row['file']}")
    for door in row["doors"]:
        if not validate_box(door["portal"]) or not validate_box(door["sill"]):
            raise ValueError(f"标注范围错误 {row['file']}")


def read_annotations(folder: Path, images: set[str]) -> dict[str, dict]:
    path = folder / "annotations.jsonl"
    annotations = {}
    for row in read_rows(path) if path.exists() else ():
        validate_annotation(row)
        if row["file"] not in images or row["file"] in annotations:
            raise ValueError(f"标注重复或找不到图片 {row['file']}")
        annotations[row["file"]] = row
    return annotations


def propose_sills(path: Path) -> list[list[int]]:
    import numpy as np
    from PIL import Image
    from silverpalace.hotel.doorway import find_thresholds

    with Image.open(path) as image:
        frame = np.asarray(image.convert("RGB"))[:, :, ::-1]
    return [[band.left, band.y - band.height // 2, band.right, band.y + band.height // 2]
            for band in find_thresholds(frame)]


def write_candidates(folder: Path, frames: list[dict], annotations: dict[str, dict]) -> None:
    path = folder / "candidates.jsonl"
    with path.with_suffix(".part").open("w", encoding="utf8") as output:
        for frame in frames:
            name = frame["file"]
            if frame["objective"] != "door" or name in annotations:
                continue
            row = dict(file=name, candidates=propose_sills(folder / name))
            output.write(json.dumps(row) + "\n")
    path.with_suffix(".part").replace(path)


def summarize(path: Path, propose: bool) -> None:
    folder = path.parent
    frames = read_rows(path)
    images = {row["file"] for row in frames}
    if len(images) != len(frames) or any(Path(name).name != name or not (folder / name).is_file() for name in images):
        raise ValueError(f"图片缺失或重复 {folder}")
    annotations = read_annotations(folder, images)
    statuses = Counter(row["status"] for row in annotations.values())
    print(f"{folder.relative_to(DATA_ROOT)} · {len(images)} 张 · 初标 {statuses['draft']} · 已复核 {statuses['verified']}")
    if (folder / "holdout.json").exists():
        audit = json.loads((folder / "holdout.json").read_text("utf8"))
        counts = Counter()
        for segment in audit["segments"].values():
            counts[segment["condition"]] += segment["count"]
        print(f"  仅验证 · {audit['group']} · 已审核 {dict(counts)}")
    for wing in sorted({row["wing"] for row in frames}):
        rows = [row for row in frames if row["wing"] == wing]
        rooms = sorted({row["room"] for row in rows if row["room"]})
        checkout = sum(row["objective"] == "checkout" for row in rows)
        print(f"  {wing} · {len(rows)} 张 · 含退房 {checkout} 张 · 房间 {rooms}")
    if propose and not (folder / "holdout.json").exists():
        write_candidates(folder, frames, annotations)


def review(propose: bool) -> None:
    for group in ("seed", "sessions"):
        for path in sorted((DATA_ROOT / group).glob("*/frames.jsonl")):
            summarize(path, propose)
