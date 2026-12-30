from collections.abc import Callable
from dataclasses import dataclass
from random import uniform

import numpy as np

from .connection import monotonic
from .navigation import GameNavigator
from .vision import Point, find_text


BEANS = ((1004, 177), (1101, 177), (1198, 177))
CUPS = ((1004, 328), (1101, 328), (1198, 328))
INGREDIENTS = (*BEANS, *CUPS, (1004, 478))
NEXT = (1098, 658)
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
        self.navigator.wait(uniform(0.43, 0.77) if step == 1 else uniform(0.33, 0.63))
        for point in options:
            if not self.click_option(point, step):
                return
            self.navigator.wait(uniform(0.27, 0.53))
        if self.click_option(NEXT, step):
            self.navigator.wait(uniform(0.45, 0.75))

    def play(self, is_result: Callable[[np.ndarray], bool]) -> None:
        self.report("正在按订单制作咖啡，持续至本轮营业结束")
        last_step = 0
        last_submission = monotonic()
        while True:
            image = self.navigator.capture()
            step = identify_panel(image)
            if not step and is_result(image):
                return
            if monotonic() - last_submission > 65:
                raise TimeoutError("咖啡订单长时间没有进展，未确认结算。")
            if not step or step == last_step or not self.verify_panel(image, step):
                self.navigator.wait(0.15 if step else 0.3)
                continue
            options = read_bean_and_cup(image) if step == 1 else read_ingredients(image)
            if options is None:
                self.navigator.wait(0.15)
                continue
            self.submit_step(options, step)
            last_step = step
            last_submission = monotonic()
