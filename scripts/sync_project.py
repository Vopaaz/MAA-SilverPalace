import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS = {
    "version": "1.0",
    "instances": [],
    "settings": {
        "theme": "system",
        "language": "zh-CN",
        "webServerEnabled": False,
        "allowLanAccess": False,
        "helpImproveSoftware": False,
        "scheduledUpdateCheckEnabled": False,
        "autoRunOnLaunch": False,
        "sidePanelExpanded": False,
        "onboardingCompleted": True,
        "screenshotPanelExpanded": False,
        "showOptionPreview": True,
    },
}


def sync_project(assets: Path, runtime: Path) -> None:
    for source in assets.rglob("*.json"):
        destination = runtime / source.relative_to(assets)
        contents = source.read_bytes()
        json.loads(contents)
        if not destination.exists() or destination.read_bytes() != contents:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(contents)

    name = json.loads((assets / "interface.json").read_bytes())["name"]
    config = runtime / "config" / f"mxu-{name}.json"
    if not config.exists():
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(DEFAULT_SETTINGS, indent=4), encoding="utf-8")


if __name__ == "__main__":
    sync_project(ROOT / "assets", ROOT / "runtime")
