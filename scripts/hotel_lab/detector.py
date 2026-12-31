import math

import torch
from torch import nn
from torch.nn import functional as functional
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


WIDTH, HEIGHT = 640, 360
STRIDE = 8
ROWS, COLUMNS = HEIGHT // STRIDE, WIDTH // STRIDE
WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        features = mobilenet_v3_small(weights=WEIGHTS).features
        self.edges = features[:2]
        self.texture = features[2:4]
        self.structure = features[4:9]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.requires_grad_(False)
        self.eval()

    def forward(self, rgb):
        edges = self.edges((rgb - self.mean) / self.std)
        texture = self.texture(edges)
        context = functional.interpolate(self.structure(texture), scale_factor=2, mode="nearest")
        return torch.cat((functional.avg_pool2d(edges, 2), texture, context[:, :, :ROWS, :COLUMNS]), dim=1)


def build_head():
    head = nn.Sequential(
        nn.BatchNorm2d(88),
        nn.Dropout2d(.12),
        nn.Conv2d(88, 32, 1, bias=False),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 9, 1),
    )
    nn.init.constant_(head[-1].bias[0], -3.5)
    return head


def encode_door(door: dict, flip: bool, anchor: str = "sill") -> tuple[int, int, list[float]]:
    left, top, right, bottom = door["portal"]
    start, high, end, low = door["sill"]
    width, height = (right - left) / 2, (bottom - top) / 2
    center_x, center_y = (left + right) / 4, (top + bottom) / 4
    x, y = (start + end) / 4, (high + low) / 4
    if flip:
        x, center_x = WIDTH - x, WIDTH - center_x
    if anchor == "crown":
        target_x, target_y = center_x, center_y - .35 * height
    else:
        target_x, target_y = x, y
    grid_x, grid_y = target_x / STRIDE, target_y / STRIDE
    col, row = math.floor(grid_x), math.floor(grid_y)
    values = [1., grid_x - col - .5, grid_y - row - .5, math.log(width / 24), math.log(height / 48),
              (center_x - x) / width, (center_y - y) / height + .5,
              math.log((end - start) / 40), math.log((low - high) / 12)]
    return row, col, values


def build_target(doors: tuple[dict, ...], flip: bool, anchor: str = "sill"):
    target = torch.zeros(9, ROWS, COLUMNS)
    for door in doors:
        row, col, values = encode_door(door, flip, anchor)
        if 0 <= row < ROWS and 0 <= col < COLUMNS:
            target[:, row, col] = torch.tensor(values)
    return target


def compute_loss(raw, target):
    logits = raw[:, 0]
    positive = target[:, 0].bool()
    count = positive.sum().clamp_min(1)
    signed = torch.where(positive, -logits, logits)
    detection = functional.softplus(signed) * torch.sigmoid(signed).square()
    difference = raw[:, 1:] - target[:, 1:]
    regression = functional.smooth_l1_loss(difference, torch.zeros_like(difference), beta=.2, reduction="none")
    return (detection.sum() + (regression.sum(dim=1) * positive).sum() * .35) / count


class DoorDetector(nn.Module):
    def __init__(self, extractor, head, anchor="sill"):
        super().__init__()
        if anchor not in ("sill", "crown"):
            raise ValueError("未知的入口定位方式。")
        self.anchor = anchor
        self.extractor = extractor
        self.head = head
        rows, cols = torch.meshgrid(torch.arange(ROWS), torch.arange(COLUMNS), indexing="ij")
        self.register_buffer("grid", torch.stack((cols, rows))[None].float() + .5)

    def forward(self, rgb):
        return self.decode(self.head(self.extractor(rgb)))

    def decode(self, raw):
        scores = raw[:, :1].sigmoid()
        peaks = functional.max_pool2d(scores, 3, stride=1, padding=1)
        confidence = torch.where(scores == peaks, scores, torch.zeros_like(scores))
        x, y = ((self.grid + raw[:, 1:3]) * STRIDE).split(1, dim=1)
        w, h, sw, sh = raw[:, (3, 4, 7, 8)].clamp(-4, 3).exp().split(1, dim=1)
        width, height = 24 * w, 48 * h
        offset_x = width * raw[:, 5:6]
        offset_y = height * (raw[:, 6:7] - .5)
        if self.anchor == "crown":
            cx, cy = x, y + height * .35
            x, y = cx - offset_x, cy - offset_y
        else:
            cx, cy = x + offset_x, y + offset_y
        zero = torch.zeros_like(confidence)
        portals = torch.cat((cx, cy, width, height, confidence, zero), dim=1)
        sill_scores = torch.where(confidence >= .3, confidence + .0001 * (1 - confidence), zero)
        sills = torch.cat((x, y, 20 * sw, 6 * sh, zero, sill_scores), dim=1)
        return torch.cat((portals.flatten(2), sills.flatten(2)), dim=2)
