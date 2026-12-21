from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


MODEL_DIRECTORY = Path(__file__).resolve().parents[1] / "runtime/resource/model/ocr"
ASSET_COMMIT = "dabcd4681ac990dc4361de26416d986abd80e4aa"
MODEL_URL = f"https://raw.githubusercontent.com/MaaXYZ/MaaCommonAssets/{ASSET_COMMIT}/OCR/ppocr_v5/zh_cn"
MODEL_HASHES = {
    "det.onnx": "8c3b7ee97913a7942b8565669dc9acbe8846fbbaf4b63e1d7fdb339005574a33",
    "keys.txt": "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b",
    "rec.onnx": "31fb844ce3a4aaf13e4bea62ae35f43bd9a509966061980c30db9b248c542a6b",
}


def compute_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def install_model(name: str, expected_hash: str) -> None:
    destination = MODEL_DIRECTORY / name
    if destination.is_file() and compute_sha256(destination) == expected_hash:
        print(f"Verified {name}")
        return

    print(f"Downloading {name}")
    with TemporaryDirectory(dir=MODEL_DIRECTORY) as directory:
        download = Path(directory) / name
        with urlopen(f"{MODEL_URL}/{name}", timeout=60) as source, download.open("wb") as target:
            copyfileobj(source, target)
        if compute_sha256(download) != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {name}")
        download.replace(destination)
    print(f"Installed {name}")


def main() -> None:
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, expected_hash in MODEL_HASHES.items():
        install_model(name, expected_hash)


if __name__ == "__main__":
    main()
