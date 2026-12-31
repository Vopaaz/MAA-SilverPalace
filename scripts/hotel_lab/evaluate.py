import argparse
import json
from time import perf_counter

import numpy as np
import onnx
import onnxruntime
from PIL import Image

from .corpus import DATA_ROOT, LAB, load_independent_group, write_json
from .metrics import select_framework_boxes, select_pairs, summarize_frames


def prepare_input(image):
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint16)
    total = pixels[::2, ::2] + pixels[::2, 1::2] + pixels[1::2, ::2] + pixels[1::2, 1::2]
    resized = (total + 2) // 4
    return np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32) / 255


def map_box(box):
    x, y, w, h = map(float, box[:4])
    left, top = int(2 * x - w), int(2 * y - h)
    return [max(0, left), max(0, top), min(1280, left + int(2 * w)), min(720, top + int(2 * h))]


def decode_output(output):
    portals, sills = np.split(output[0].T, 2)
    candidates = []
    for index in np.flatnonzero(portals[:, 4] >= .3):
        portal, sill = portals[index], sills[index]
        x1, y1, x2, y2 = map_box(sill)
        candidates.append(dict(score=float(portal[4]), sill_score=float(sill[5]), box=map_box(portal),
                               sill=[x1, y1, x2, y2], point=[(x1 + x2) / 2, (y1 + y2) / 2]))
    selected = select_framework_boxes(candidates)
    return select_pairs(candidates, selected), selected


def load_model(model):
    onnx.checker.check_model(str(model))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def run_frame(session, sample):
    with Image.open(DATA_ROOT / sample["file"]) as image:
        pixels = prepare_input(image)
    start = perf_counter()
    output = session.run(None, {"rgb": pixels})[0]
    latency = (perf_counter() - start) * 1000
    detections, boxes = decode_output(output)
    return dict(sample, detections=detections, boxes=boxes, milliseconds=latency)


def evaluate(folder, holdout=None):
    session = load_model(folder / "bundle" / "model" / "detect" / "door.onnx")
    split = json.loads((folder / "split.json").read_text("utf8"))
    groups = {"validation": split["validation"], "train": split["train"]}
    report = folder
    if holdout:
        objective = split["parameters"].get("objective", "door")
        groups = {"validation": load_independent_group(split["train"], holdout, objective)}
        report = folder / "holdout" / holdout
        if report.resolve().parent != (folder / "holdout").resolve():
            raise ValueError("验证组名称无效。")
        report.mkdir(exist_ok=True, parents=True)
    results = {}
    for group, samples in groups.items():
        rows = [run_frame(session, sample) for sample in samples]
        write_json(report / f"{group}.json", rows)
        results[group] = {str(limit): summarize_frames(rows, limit) for limit in (.3, .4, .5, .6)}
        results[group]["latency_ms_p50_p95"] = np.percentile([row["milliseconds"] for row in rows], [50, 95]).tolist()
        print(group, results[group]["0.3"], results[group]["latency_ms_p50_p95"])
    write_json(report / "scores.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--holdout")
    args = parser.parse_args()
    evaluate(LAB / args.name, args.holdout)
