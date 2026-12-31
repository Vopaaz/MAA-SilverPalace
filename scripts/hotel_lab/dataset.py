import json
import re
import shutil
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .motion import measure_background_change, measure_pan, sample_luminance


DATA_ROOT = Path(__file__).resolve().parents[2] / "hotel-data"
MAX_IMAGES = 3600
MAX_BYTES = 512 * 1024**2
RESERVE_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class Scene:
    wing: str
    room: int | None
    objective: str


def identify_objective(text: str) -> str | None:
    if "房间" in text and "门" in text or "扇门" in text and "进" in text:
        return "door"
    if "结算" in text and "交" in text:
        return "checkout"
    return None


def identify_scene(wing: str, counter: str, objective: str) -> Scene | None:
    names = ("辉煌岁月", "窃语与秘辛", "摩登时代")
    name = next((item for item in names if item[:2] in wing and "层" in wing), None)
    if not name:
        return None
    match = re.match(r"^(\d{1,2})/", counter)
    room = int(match[1]) if match and 1 <= int(match[1]) <= 13 else None
    return Scene(name, room, objective)


def frame_signature(image: np.ndarray) -> np.ndarray:
    region = image[80:640, 80:1200:4, 1]
    return region[::4].reshape(35, 4, 70, 4).mean(axis=(1, 3), dtype=np.float32)


class FrameFilter:
    def __init__(self) -> None:
        self.recent: deque[np.ndarray] = deque(maxlen=12)

    def accept(self, image: np.ndarray) -> bool:
        signature = frame_signature(image)
        if any(np.mean(np.abs(signature - previous)) < 3.5 for previous in self.recent):
            return False
        self.recent.append(signature)
        return True


def encode_sample(image: np.ndarray) -> bytes:
    from io import BytesIO

    from PIL import Image

    if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        raise ValueError("采样需要 1280 × 720 的 BGR 画面。")
    rgb = image[:, :, ::-1].copy()
    rgb[694:, :280] = 0
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="JPEG", quality=94, subsampling=0)
    return stream.getvalue()


class SampleLimitReached(Exception):
    pass


class MotionSampler:
    def __init__(self) -> None:
        self.previous = None
        self.count = 0

    def sample(self, image, timestamp_ms, duplicate):
        if self.count >= 8:
            return None
        current = sample_luminance(image)
        previous = self.previous
        self.previous = timestamp_ms, current
        if not duplicate or not previous or not 0 < timestamp_ms - previous[0] <= 750:
            return None
        self.count += 1
        return dict(time_ms=timestamp_ms, elapsed_ms=timestamp_ms - previous[0],
                    pan=measure_pan(previous[1], current),
                    background_change=measure_background_change(previous[1], current))


class Recording:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=False)
        self.count = 0
        self.size = 0
        self.segment = 0
        self.last_scene: Scene | None = None
        self.last_seen_ms = 0
        self.filter = FrameFilter()
        self.motion = MotionSampler()

    def record(self, image: np.ndarray, scene: Scene, timestamp_ms: int) -> bool:
        starts_segment = self.starts_segment(scene, timestamp_ms)
        if starts_segment:
            self.filter = FrameFilter()
            self.motion = MotionSampler()
            self.segment += 1
        self.last_seen_ms = timestamp_ms
        if starts_segment or scene.room is not None:
            self.last_scene = scene
        accepted = self.filter.accept(image)
        probe = self.motion.sample(image, timestamp_ms, not accepted)
        if probe:
            self.save_probe(probe)
        if not accepted:
            return False
        self.save_image(image, scene, timestamp_ms)
        return True

    def save_probe(self, probe: dict) -> None:
        payload = (json.dumps(dict(probe, segment=self.segment)) + "\n").encode("utf8")
        self.check_space(len(payload))
        with (self.folder / "motion.jsonl").open("ab") as output:
            output.write(payload)
        self.size += len(payload)

    def save_image(self, image: np.ndarray, scene: Scene, timestamp_ms: int) -> None:
        payload = encode_sample(image)
        self.check_space(len(payload))
        path = self.folder / f"{self.count + 1:05d}.jpg"
        metadata = dict(file=path.name, segment=self.segment, time_ms=timestamp_ms, **asdict(scene))
        pending = path.with_suffix(".part")
        pending.write_bytes(payload)
        pending.replace(path)
        with (self.folder / "frames.jsonl").open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        self.count += 1
        self.size += len(payload)

    def starts_segment(self, scene: Scene, timestamp_ms: int) -> bool:
        previous = self.last_scene
        return (not previous or timestamp_ms - self.last_seen_ms > 5000
                or previous.wing != scene.wing or previous.objective != scene.objective
                or previous.room is not None and scene.room is not None and previous.room != scene.room)

    def check_space(self, length: int) -> None:
        if self.count >= MAX_IMAGES or self.size + length > MAX_BYTES:
            raise SampleLimitReached("本批达到 3600 张或 512 MiB 上限。")
        if shutil.disk_usage(self.folder).free < RESERVE_BYTES + length:
            raise SampleLimitReached("磁盘剩余空间不足 2 GiB。")
