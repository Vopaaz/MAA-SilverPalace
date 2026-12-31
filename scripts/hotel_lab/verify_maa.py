import argparse
import json
import sys

import numpy as np
from maa.controller import CustomController
from maa.define import LoggingLevelEnum
from maa.pipeline import JNeuralNetworkDetect
from maa.resource import Resource
from maa.tasker import Tasker

from .corpus import DATA_ROOT, LAB, write_json


class OfflineController(CustomController):
    def connect(self):
        return True

    def request_uuid(self):
        return "offline-portal-verification"

    def screencap(self):
        raise RuntimeError("仅允许传入本地图片。")

    def reject_input(self, *args):
        return False

    start_app = stop_app = click = swipe = touch_down = touch_up = touch_move = reject_input
    click_key = input_text = key_down = key_up = reject_input


class OfflineVerifier:
    def __init__(self, folder):
        Tasker.set_log_dir(folder / "framework-logs")
        Tasker.set_stdout_level(LoggingLevelEnum.Error)
        Tasker.set_save_on_error(False)
        Tasker.set_save_draw(False)
        self.controller = OfflineController()
        self.resource = Resource()
        self.resource.use_cpu()
        self.tasker = Tasker()
        if not self.controller.post_connection().wait().succeeded:
            raise RuntimeError("离线控制器初始化失败。")
        if not self.resource.post_bundle(folder / "bundle").wait().succeeded:
            raise RuntimeError("无法读取离线模型。")
        if not self.tasker.bind(self.resource, self.controller):
            raise RuntimeError("无法绑定离线资源。")

    def detect(self, file):
        from PIL import Image

        with Image.open(DATA_ROOT / file) as image:
            pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        params = JNeuralNetworkDetect(model="door.onnx", threshold=[.3])
        task = self.tasker.post_recognition("NeuralNetworkDetect", params, pixels).wait().get()
        if not task or not task.nodes or not task.nodes[0].recognition:
            raise RuntimeError(f"无法读取识别结果 {file}")
        return task.nodes[0].recognition.filtered_results


def compare_detections(row, actual):
    expected = [(int(key == "sill"), box, score) for _, key, box, score in row["boxes"]]
    remaining = list(actual)
    for index, box, score in expected:
        result = next((item for item in remaining if matches(item, index, box, score)), None)
        if result is None:
            return False
        remaining.remove(result)
    return not remaining


def matches(item, index, box, score):
    if item.cls_index != index or abs(item.score - score) > .001:
        return False
    x, y, w, h = item.box
    return max(abs(a - b) for a, b in zip((x, y, x + w, y + h), box)) <= 1


def read_box(item):
    left, top, width, height = item.box
    return [left, top, left + width, top + height]


def read_pairs(actual):
    from .pairing import pair_boxes

    boxes = [(item.cls_index, read_box(item), item.score) for item in actual]
    return pair_boxes(boxes)


def pairs_agree(expected, pairs):
    unmatched = list(pairs)
    for detection in expected:
        match = next((pair for pair in unmatched if abs(pair["score"] - detection["score"]) <= .001
                      and all(abs(a - b) <= 1 for key in ("sill", "box")
                              for a, b in zip(pair[key], detection[key]))), None)
        if match is None:
            return False
        unmatched.remove(match)
    return not unmatched


def verify(folder, holdout=None):
    sys.path.append(str(DATA_ROOT.parent / "runtime" / "hotel-tools"))
    verifier = OfflineVerifier(folder)
    report_folder = folder / "holdout" / holdout if holdout else folder
    rows = json.loads((report_folder / "validation.json").read_text("utf8"))
    failures = []
    count = 0
    paired = []
    for row in rows:
        actual = verifier.detect(row["file"])
        count += len(actual)
        detections = read_pairs(actual)
        paired.append(dict(file=row["file"], detections=detections))
        if not compare_detections(row, actual) or not pairs_agree(row["detections"], detections):
            failures.append(row["file"])
    report = dict(frames=len(rows), boxes=count, pairs=sum(len(row["detections"]) for row in paired),
                  discrepancies=failures)
    write_json(report_folder / "maa-pairs.json", paired)
    write_json(report_folder / "maa.json", report)
    print(report)
    if failures or not count:
        raise RuntimeError("MaaFramework 输出尚未通过验证。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--holdout")
    args = parser.parse_args()
    verify(LAB / args.name, args.holdout)
