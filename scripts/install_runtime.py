from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class Release:
    repository: str
    version: str
    filename: str
    sha256: str

    @property
    def url(self) -> str:
        return f"https://github.com/MaaXYZ/{self.repository}/releases/download/{self.version}/{self.filename}"


MXU = Release(
    "MXU",
    "v2.14.0-beta.1",
    "MXU-win-x86_64-v2.14.0-beta.1.zip",
    "82fc8d6c90037d6cc41c6d225b741efc3a032c330cf0ea87ea3524ac3357faef",
)
FRAMEWORK = Release(
    "MaaFramework",
    "v6.1.0-rc.1",
    "MAA-win-x86_64-v6.1.0-rc.1.zip",
    "c42a40e28952b7634bc56bbbb4f584e9857d4c416aa2b311f4a63663d65424dd",
)


def verify_archive(path: Path, release: Release) -> bool:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest() == release.sha256


def get_archive(cache: Path, release: Release) -> Path:
    destination = cache / release.filename
    if destination.is_file() and verify_archive(destination, release):
        print(f"Verified {release.filename}")
        return destination
    print(f"Downloading {release.filename}")
    with TemporaryDirectory(dir=cache) as directory:
        download = Path(directory) / release.filename
        with urlopen(release.url, timeout=120) as source, download.open("wb") as target:
            copyfileobj(source, target)
        if not verify_archive(download, release):
            raise ValueError(f"SHA-256 mismatch for {release.filename}")
        download.replace(destination)
    return destination


def extract_file(archive: ZipFile, name: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(name) as source, path.open("wb") as target:
        copyfileobj(source, target)


def stage_framework(archive: ZipFile, target: Path) -> None:
    for name in archive.namelist():
        path = Path(name)
        if path.parent == Path("bin") and path.suffix in {".dll", ".exe"} and not path.name.startswith("MaaNode"):
            extract_file(archive, name, target / path.name)
        elif name == "LICENSE.md" or name == "share/MaaAgentBinary/LICENSE":
            extract_file(archive, name, target / path)
        elif path.is_relative_to("share/licenses") and ".." not in path.parts and not name.endswith("/"):
            extract_file(archive, name, target / path)


def install_runtime(runtime: Path) -> None:
    cache = runtime / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    mxu = get_archive(cache, MXU)
    framework = get_archive(cache, FRAMEWORK)
    with TemporaryDirectory(dir=runtime) as directory:
        staging = Path(directory)
        with ZipFile(mxu) as archive:
            extract_file(archive, "mxu.exe", staging / "MAA-SilverPalace.exe")
            extract_file(archive, "LICENSE", staging / "LICENSE-MXU")
        with ZipFile(framework) as archive:
            stage_framework(archive, staging / "maafw")
        for source in staging.rglob("*"):
            if source.is_file():
                destination = runtime / source.relative_to(staging)
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.replace(destination)
    print("Installed MXU and MaaFramework")


if __name__ == "__main__":
    install_runtime(Path(__file__).resolve().parents[1] / "runtime")
