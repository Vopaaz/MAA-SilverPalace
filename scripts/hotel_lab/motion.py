import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def sample_luminance(frame):
    if frame.shape[:2] != (720, 1280):
        raise ValueError("需要 1280 × 720 的回放帧。")
    channel = frame[:, :, 1] if frame.ndim == 3 else frame
    return channel[1::4, 1::4].reshape(90, 2, 160, 2).mean(axis=(1, 3), dtype=np.float32)


def normalized_patches(image, rows):
    windows = sliding_window_view(image, (7, 12))
    patches = windows[rows, 4:-4:2].reshape(len(rows), -1, 84)
    centered = patches - patches.mean(axis=2, keepdims=True)
    norms = np.sqrt(np.sum(centered ** 2, axis=2, keepdims=True))
    return centered / np.maximum(norms, 35)


def find_shifts(previous, current, rows):
    first = normalized_patches(previous, rows)[:, ::5]
    scores = np.maximum.reduce([np.einsum("rij,rkj->rik", first, normalized_patches(current, rows + dy))
                                for dy in (-3, 0, 3)])
    offsets = np.arange(scores.shape[2])
    best = scores.argmax(axis=2)
    quality = scores.max(axis=2)
    runner_up = np.where(abs(offsets - best[:, :, None]) > 3, scores, -1.).max(axis=2)
    columns = np.arange(first.shape[1]) * 5
    reliable = (quality > .78) & (quality - runner_up > .055)
    overlay = (rows[:, None] < 30) & (columns < 12)
    character = (rows[:, None] > 20) & (columns >= 13) & (columns < 33)
    return (best - columns)[reliable & ~overlay & ~character]


def measure_pan(previous, current):
    shifts = find_shifts(previous, current, np.arange(8, 54, 7))
    if len(shifts) < 5:
        return None
    groups = abs(shifts - shifts[:, None]) <= 3
    inliers = groups[groups.sum(axis=1).argmax()]
    if inliers.sum() < max(5, len(shifts) * .42):
        return None
    return round(float(np.median(shifts[inliers])) * 16)


def measure_background_change(previous, current):
    def sample_sides(view):
        sides = np.concatenate((view[30:80, :30], view[10:60, 120:]), axis=1)
        return sides.reshape(10, 5, 14, 5)

    first = sample_sides(previous)
    second = sample_sides(current)
    textured = first.std(axis=(1, 3)) >= 5
    if textured.sum() < 12:
        return None
    changes = np.abs(second - first).mean(axis=(1, 3))
    return float((changes[textured] >= 3).mean())


def estimate_motion(rows):
    from PIL import Image

    from .corpus import DATA_ROOT

    previous = None
    segment = None
    for row in rows:
        with Image.open(DATA_ROOT / row["file"]) as image:
            current = sample_luminance(np.asarray(image.convert("RGB")))
        key = row["wing"], row["objective"], row["segment"]
        shift = measure_pan(previous, current) if segment == key else None
        change = measure_background_change(previous, current) if segment == key else None
        yield dict(row, pan=shift, background_change=change)
        previous, segment = current, key
