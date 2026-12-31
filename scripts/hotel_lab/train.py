import argparse
import ctypes
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as functional

from .corpus import DATA_ROOT, LAB, Sample, freeze_split, load_split, write_json
from .detector import HEIGHT, WEIGHTS, WIDTH, DoorDetector, FeatureExtractor, build_head, build_target, compute_loss


SEED = 317


def configure_cpu(threads: int) -> None:
    if os.name == "nt":
        system = ctypes.windll.kernel32
        system.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    torch.hub.set_dir(str(LAB / "torch" / "hub"))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)


def read_frame(file: str):
    with Image.open(DATA_ROOT / file) as image:
        if image.size != (1280, 720):
            raise ValueError(f"意外的尺寸 {file}")
        pixels = np.array(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BOX))
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255


def change_lighting(frame, random):
    if random.random() < .5:
        frame = frame.mean(dim=0, keepdim=True).expand_as(frame)
    gains = torch.tensor(random.uniform(.7, 1.3, (3, 1, 1)), dtype=frame.dtype)
    return (frame.pow(random.uniform(.75, 1.25)) * gains).clamp(0, 1)


def scale_view(frame, doors, random):
    scale = float(np.exp(random.uniform(-.36, .90)))
    height, width = round(HEIGHT * scale), round(WIDTH * scale)
    resized = functional.interpolate(frame[None], (height, width), mode="bilinear",
                                     align_corners=False, antialias=True)[0]
    dx, dy = round((WIDTH - width) * random.random()), round((HEIGHT - height) * random.random())
    view = functional.pad(resized, (dx, WIDTH - width - dx, dy, HEIGHT - height - dy), mode="replicate")

    def transform(box):
        return [v * factor + bias * 2 for v, factor, bias in
                zip(box, (width / WIDTH, height / HEIGHT) * 2, (dx, dy) * 2)]

    transformed = tuple({key: transform(box) for key, box in door.items()} for door in doors)
    return view, transformed


def augment(sample: Sample, random: np.random.Generator, anchor: str):
    frame = read_frame(sample.file)
    for flip in (False, True):
        yield frame.flip(2) if flip else frame, build_target(sample.doors, flip, anchor)
        for _ in range(2):
            view, doors = scale_view(frame, sample.doors, random)
            yield change_lighting(view.flip(2) if flip else view, random), build_target(doors, flip, anchor)


@torch.no_grad()
def prepare_features(model, samples):
    random = np.random.default_rng(SEED)
    features, targets = [], []
    for start in range(0, len(samples), 4):
        views = [pair for item in samples[start:start + 4] for pair in augment(item, random, model.anchor)]
        frames, truth = zip(*views)
        batch = torch.stack(frames).contiguous(memory_format=torch.channels_last)
        features.append(model.extractor(batch).half())
        targets.append(torch.stack(truth))
    return torch.cat(features), torch.cat(targets)


def train_epoch(model, optimizer, features, targets, epoch):
    torch.manual_seed(SEED + epoch)
    order = torch.randperm(len(features), generator=torch.Generator().manual_seed(SEED + epoch))
    losses = []
    for indices in order.split(16):
        frames = features[indices].float().contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(model(frames), targets[indices])
        if not torch.isfinite(loss):
            raise ValueError("损失异常，已保留上次完整的检查点。")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def fit(folder, model, samples, epochs):
    checkpoint = folder / "checkpoint.pt"
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00025)
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
    if len(history) == epochs:
        return
    started = time.perf_counter()
    features, targets = prepare_features(model, samples)
    print(f"Prepared {len(features)} views in {time.perf_counter() - started:.1f}s", flush=True)
    for epoch in range(len(history), epochs):
        start = time.perf_counter()
        loss = train_epoch(model.head, optimizer, features, targets, epoch)
        schedule.step()
        history.append(dict(epoch=epoch + 1, loss=loss, seconds=time.perf_counter() - start))
        state = dict(head=model.head.state_dict(), optimizer=optimizer.state_dict(),
                     schedule=schedule.state_dict(), history=history)
        torch.save(state, checkpoint.with_suffix(".part"))
        checkpoint.with_suffix(".part").replace(checkpoint)
        write_json(folder / "history.json", history)
        print(history[-1], flush=True)


def export_model(folder, model):
    destination = folder / "bundle" / "model" / "detect" / "door.onnx"
    destination.parent.mkdir(exist_ok=True, parents=True)
    example = torch.zeros((1, 3, HEIGHT, WIDTH))
    torch.onnx.export(model.eval(), example, destination.with_suffix(".part"), dynamo=False,
                      opset_version=17, input_names=["rgb"], output_names=["doors"])
    destination.with_suffix(".part").replace(destination)
    print(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", required=True, nargs="+")
    parser.add_argument("--name", required=True)
    parser.add_argument("--objective", choices=("door", "checkout"), default="door")
    parser.add_argument("--anchor", choices=("sill", "crown"), default="sill")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    folder = LAB / args.name
    if folder.resolve().parent != LAB.resolve() or args.epochs < 1:
        parser.error("请使用有效的实验名和正数训练轮数。")
    folder.mkdir(parents=True, exist_ok=True)
    configure_cpu(args.threads)
    train, validation = load_split(set(args.holdout), args.objective)
    parameters = dict(seed=SEED, weights=WEIGHTS.url, epochs=args.epochs, threads=args.threads,
                      torch=str(torch.__version__), size=[WIDTH, HEIGHT], architecture=f"{args.anchor}-v2")
    if args.objective != "door":
        parameters["objective"] = args.objective
    freeze_split(folder, train, validation, parameters)
    print(f"{len(train)} training images, {len(validation)} held out", flush=True)
    model = DoorDetector(FeatureExtractor(), build_head(), args.anchor).to(memory_format=torch.channels_last)
    fit(folder, model, train, args.epochs)
    export_model(folder, model)


if __name__ == "__main__":
    main()
