import argparse
import json
import sys
from dataclasses import asdict

import numpy as np

from .corpus import DATA_ROOT, LAB, read_holdout, select_frames, write_json
from .review import read_rows


def describe_signs(fields):
    from silverpalace.hotel.rooms import DOORS, find_interaction, locate, normalize_door, read_objective

    candidates = map(normalize_door, locate(fields, 30, 8, 1250, 450))
    signs = [asdict(item) for item in candidates if item.label in (*DOORS, "退房离店")
             and (item.point[0] >= 270 or item.point[1] >= 185)]
    return dict(signs=signs, interaction=find_interaction(fields), goal=read_objective(fields))


def create_reader(folder):
    from maa.define import LoggingLevelEnum
    from maa.tasker import Tasker

    from .capture import HotelReader
    from .verify_maa import OfflineController

    Tasker.set_log_dir(folder / "framework-logs")
    Tasker.set_stdout_level(LoggingLevelEnum.Error)
    Tasker.set_save_on_error(False)
    Tasker.set_save_draw(False)
    controller = OfflineController()
    if not controller.post_connection().wait().succeeded:
        raise RuntimeError("离线识别初始化失败。")
    return HotelReader(controller)


def read_signs(tasker, image_path):
    from maa.pipeline import JOCR
    from PIL import Image

    with Image.open(image_path) as image:
        pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    tasker.clear_cache()
    options = JOCR(roi=(0, 0, 1280, 460))
    result = tasker.post_recognition("OCR", options, pixels).wait().get()
    if not result or not result.nodes or not result.nodes[0].recognition:
        raise RuntimeError(f"读取失败 {image_path}")
    return describe_signs(result.nodes[0].recognition.all_results)


def collect_signs(batch):
    sys.path.append(str(DATA_ROOT.parent / "runtime" / "hotel-tools"))
    folder = LAB / "signs" / batch.name
    folder.mkdir(exist_ok=True, parents=True)
    reader = create_reader(folder)
    frames = read_rows(batch / "frames.jsonl")
    audit = read_holdout(batch)
    for objective in ("door", "checkout"):
        path = folder / f"{objective}.json"
        cached = json.loads(path.read_text("utf8")) if path.exists() else {}
        results = {}
        for frame in select_frames(frames, objective, audit):
            source = batch / frame["file"]
            name = source.relative_to(DATA_ROOT).as_posix()
            results[name] = cached.get(name) or read_signs(reader.tasker, source)
            if len(results) % 50 == 0 and name not in cached:
                write_json(path, results)
        write_json(path, results)
        print(objective, len(results), sum(bool(item["signs"]) for item in results.values()),
              sum(bool(item["interaction"]) for item in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch")
    args = parser.parse_args()
    collect_signs(DATA_ROOT / "sessions" / args.batch)
