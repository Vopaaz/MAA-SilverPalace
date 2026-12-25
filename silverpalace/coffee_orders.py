from collections.abc import Callable
from dataclasses import dataclass
from random import uniform
from time import monotonic

import numpy as np

from .navigation import GameNavigator
from .vision import Point, find_text


BEANS = ((1004, 177), (1101, 177), (1198, 177))
CUPS = ((1004, 328), (1101, 328), (1198, 328))
INGREDIENTS = (*BEANS, *CUPS, (1004, 478))
NEXT = (1098, 658)
SCORE_PER_SHARE = 500
ORDER_COLUMNS = (133, 201, 268, 336)


def normalize_icons(pixels: np.ndarray) -> np.ndarray:
    features = pixels.astype(np.float32).reshape(*pixels.shape[:-3], -1)
    centered = features - features.mean(axis=-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 0.001)


def sample_icons(image: np.ndarray, x: np.ndarray, y: np.ndarray, scale: float) -> np.ndarray:
    grid = np.arange(-21, 22, 3) * scale
    columns = np.rint(x[..., None, None] + grid).astype(int)
    rows = np.rint(y[..., None, None] + grid[:, None]).astype(int)
    return normalize_icons(image[rows, columns])


def match_icons(image: np.ndarray, centers: tuple[Point, ...]) -> np.ndarray:
    x, y = np.array(centers).T
    controls = sample_icons(image, x, y, 1.36)
    columns = np.array(ORDER_COLUMNS)[:, None, None] + np.arange(-1, 2)[None, :, None]
    orders = sample_icons(image, columns, np.arange(166, 190), 1.0)
    return (orders @ controls.T).max(axis=(1, 2))


def has_order_icon(image: np.ndarray, index: int) -> bool:
    x = ORDER_COLUMNS[index]
    patch = image[152:202, x - 22:x + 22]
    return bool(patch.max() >= 155 and patch.std() >= 23)


def read_bean_and_cup(image: np.ndarray) -> tuple[Point, Point] | None:
    if not has_order_icon(image, 0):
        return None
    bean, cup = match_icons(image, (*BEANS, *CUPS))[:2]
    flavor = int(bean[:3].argmax())
    if bean[flavor] < 0.70:
        return None
    size = int(cup[3:].argmax()) if cup[3:].max() >= 0.65 else 0
    return BEANS[flavor], CUPS[size]


def read_ingredients(image: np.ndarray) -> tuple[Point, ...]:
    scores = match_icons(image, INGREDIENTS)
    indices = (
        int(scores[i].argmax()) for i in range(1, 4)
        if has_order_icon(image, i) and scores[i].max() >= 0.69
    )
    return tuple(dict.fromkeys(INGREDIENTS[i] for i in indices))


def identify_panel(image: np.ndarray) -> int | None:
    for y in (226, 376):
        for x in (1004, 1101, 1198):
            if image[y:y + 9, x - 36:x + 36].mean() < 123:
                return None
    return 2 if image[525:535, 970:1040].mean() > 125 else 1


@dataclass
class CoffeeOrders:
    navigator: GameNavigator
    report: Callable[[str], None]

    def read_score(self, image: np.ndarray) -> int | None:
        bright = image[29:51, 1100:1250].min(axis=2) > 165
        columns = np.flatnonzero(bright.sum(axis=0) >= 2) + 1100
        gaps = np.flatnonzero(np.diff(columns) > 10)
        if not gaps.size:
            return None
        left = int(columns[gaps[-1]]) + 5
        width = 1247 - left
        if not 20 <= width <= 95:
            return None
        fields = self.navigator.screen.read(image, (left, 27, width, 26), line=True)
        if len(fields) != 1 or fields[0].score < 0.9:
            return None
        digits = fields[0].text
        if not digits.isdecimal() or abs(width - (10 + 13 * len(digits))) > 4:
            return None
        return int(digits)

    def verify_panel(self, image: np.ndarray, step: int) -> bool:
        fields = self.navigator.screen.read(image, (940, 75, 305, 201))
        labels = ("咖啡豆", "杯型") if step == 1 else ("基础配料选择", "糖浆")
        return all(find_text(fields, label) for label in labels)

    def click_option(self, point: Point, step: int) -> bool:
        nav = self.navigator
        if identify_panel(nav.capture()) != step:
            return False
        nav.ensure_visible(point)
        nav.screen.click(point)
        return True

    def submit_step(self, options: tuple[Point, ...], step: int) -> None:
        self.navigator.wait(uniform(0.38, 0.62) if step == 1 else uniform(0.28, 0.48))
        for point in options:
            if not self.click_option(point, step):
                return
            self.navigator.wait(uniform(0.22, 0.38))
        if self.click_option(NEXT, step):
            self.navigator.wait(uniform(0.4, 0.6))

    def reached_target(self, image: np.ndarray, target: int) -> bool:
        score = self.read_score(image)
        if score is None or score < target:
            return False
        self.navigator.wait(0.35)
        return self.read_score(self.navigator.capture()) == score

    def wait_for_result(self, is_result: Callable[[np.ndarray], bool]) -> None:
        self.report("已达到本轮目标营收，等待营业结算")
        deadline = monotonic() + 85
        while monotonic() < deadline:
            image = self.navigator.capture()
            if not identify_panel(image) and is_result(image):
                return
            self.navigator.wait(1)
        raise TimeoutError("营业结算超时。")

    def play(self, shares: int, is_result: Callable[[np.ndarray], bool]) -> None:
        target = shares * SCORE_PER_SHARE
        self.report(f"正在制作咖啡，目标营收 {target}")
        deadline = monotonic() + 600
        last_panel = monotonic()
        last_step = 0
        while monotonic() < deadline:
            image = self.navigator.capture()
            step = identify_panel(image)
            if not step:
                if is_result(image):
                    return
                if monotonic() - last_panel > 65:
                    raise TimeoutError("未确认咖啡制作界面或结算。")
                self.navigator.wait(0.3)
                continue
            last_panel = monotonic()
            if step == last_step or not self.verify_panel(image, step):
                self.navigator.wait(0.15)
                continue
            if step == 1:
                if self.reached_target(image, target):
                    self.wait_for_result(is_result)
                    return
                options = read_bean_and_cup(image)
                if not options:
                    self.navigator.wait(0.15)
                    continue
            else:
                options = read_ingredients(image)
            self.submit_step(options, step)
            last_step = step
        raise TimeoutError("峰值营业超时，未领取奖励。")
