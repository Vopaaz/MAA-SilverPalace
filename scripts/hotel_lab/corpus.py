import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .dataset import DATA_ROOT
from .review import read_annotations, read_rows


LAB = DATA_ROOT / "lab"


@dataclass(frozen=True)
class Sample:
    file: str
    wing: str
    room: int | None
    group: str
    doors: tuple[dict, ...]
    digest: str


def read_holdout(folder: Path) -> dict | None:
    path = folder / "holdout.json"
    if not path.exists():
        return None
    audit = json.loads(path.read_text("utf8"))
    if not audit["group"] or not audit["segments"]:
        raise ValueError(f"验证批次未指定分组或已复核片段 {folder}")
    return audit


def select_frames(frames: list[dict], objective: str, audit: dict | None) -> list[dict]:
    if objective not in ("door", "checkout"):
        raise ValueError("仅支持普通门和退房入口。")
    if audit is None:
        return [row for row in frames if row["objective"] == objective]
    segments = audit["segments"]
    selected = [row for row in frames if str(row["segment"]) in segments]
    counts = Counter((str(row["segment"]), row["objective"]) for row in selected)
    expected = {(key, item["objective"]): item["count"] for key, item in segments.items()}
    if counts != expected:
        raise ValueError("采集片段或目标有变化，请重新审核。")
    return [dict(row, condition=segments[str(row["segment"])]["condition"])
            for row in selected if row["objective"] == objective]


def read_verified_samples(folder: Path, objective: str = "door", held_out: set[str] | None = None) -> list[Sample]:
    audit = read_holdout(folder)
    if audit and audit["group"] not in (held_out or set()):
        return []
    frames = read_rows(folder / "frames.jsonl")
    images = {frame["file"] for frame in frames}
    if len(images) != len(frames) or any(name != Path(name).name for name in images):
        raise ValueError(f"无效的清单 {folder}")
    annotations = read_annotations(folder, images)
    if audit and any(row["group"] != audit["group"] for row in annotations.values()):
        raise ValueError(f"独立验证批次不能拆分 {folder}")
    return [load_sample(folder, frame, annotations[frame["file"]])
            for frame in select_frames(frames, objective, audit)
            if annotations.get(frame["file"], {}).get("status") == "verified"]


def load_sample(folder: Path, frame: dict, annotation: dict) -> Sample:
    path = folder / frame["file"]
    return Sample(path.relative_to(DATA_ROOT).as_posix(), frame["wing"], frame["room"], annotation["group"],
                  tuple(annotation["doors"]), hashlib.sha256(path.read_bytes()).hexdigest())


def split_groups(samples: list[Sample], held_out: set[str]) -> tuple[list[Sample], list[Sample]]:
    if not held_out or not held_out.issubset({sample.group for sample in samples}):
        raise ValueError("必须指定存在的独立验证组。")
    train = [sample for sample in samples if sample.group not in held_out]
    validation = [sample for sample in samples if sample.group in held_out]
    if not any(sample.doors for sample in train) or not any(sample.doors for sample in validation):
        raise ValueError("训练集和验证集都需要已复核的可见入口。")
    if {item.digest for item in train} & {item.digest for item in validation}:
        raise ValueError("同一张图不能跨组使用。")
    return train, validation


def load_split(held_out: set[str], objective: str = "door") -> tuple[list[Sample], list[Sample]]:
    folders = [path.parent for group in ("seed", "sessions")
               for path in sorted((DATA_ROOT / group).glob("*/annotations.jsonl"))]
    samples = [sample for folder in folders for sample in read_verified_samples(folder, objective, held_out)]
    return split_groups(samples, held_out)


def load_independent_group(training: list[dict], group: str, objective: str = "door") -> list[dict]:
    if group in {item["group"] for item in training}:
        raise ValueError("该局曾用于训练。")
    _, samples = load_split({group}, objective)
    if {sample.digest for sample in samples} & {item["digest"] for item in training}:
        raise ValueError("存在与原训练集相同的图片。")
    return [asdict(item) for item in samples]


def write_json(path: Path, data: object) -> None:
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf8")
    pending.replace(path)


def freeze_split(folder: Path, train: list[Sample], validation: list[Sample], parameters: dict) -> None:
    destination = folder / "split.json"
    data = dict(train=[asdict(item) for item in train], validation=[asdict(item) for item in validation],
                parameters=parameters)
    if destination.exists():
        if json.loads(destination.read_text("utf8")) != json.loads(json.dumps(data)):
            raise ValueError("数据或参数已变动，请改用新实验目录。")
        return
    write_json(destination, data)
