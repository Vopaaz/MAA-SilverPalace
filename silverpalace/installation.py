import os
import re
from dataclasses import dataclass
from pathlib import Path


CLIENT = "SilverPalaceClient.exe"
LAUNCHER = "SilverPalaceLauncherCN.exe"
SHIPPING = "SilverPalaceClient-Win64-Shipping.exe"


@dataclass(frozen=True)
class Installation:
    client: Path

    @property
    def launcher(self) -> Path:
        return self.client.parent.parent / "Launcher.exe"

    @property
    def game_directory(self) -> Path:
        return self.client.parent / "SilverPalace"

    @property
    def executable(self) -> Path:
        return self.game_directory / "Binaries" / "Win64" / SHIPPING

    @property
    def settings(self) -> Path:
        return self.game_directory / "Saved/Config/WindowsClient/GameUserSettings.ini"

    def owns_launcher(self, path: Path) -> bool:
        return (
            path.name.lower() == LAUNCHER.lower()
            and path.parent.parent == self.launcher.parent
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", path.parent.name) is not None
            and path.is_file()
        )

    @classmethod
    def from_path(cls, path: Path) -> "Installation":
        resolved = path.resolve()
        if resolved.name.lower() == "launcher.exe":
            resolved = resolved.parent / "Silver Palace" / CLIENT
        install = cls(resolved)
        if resolved.name.lower() != CLIENT.lower() or not resolved.is_file() or not install.executable.is_file():
            raise ValueError(f"未找到完整的国服客户端，请选择 {CLIENT}。")
        candidates = install.launcher.parent.glob(f"*/{LAUNCHER}")
        if not install.launcher.is_file() or not any(map(install.owns_launcher, candidates)):
            raise ValueError("客户端上级目录中没有找到白银之城国服启动器。")
        return install


def detect_installation() -> Installation | None:
    import win32com.client
    import pywintypes

    for variable in ("APPDATA", "PROGRAMDATA"):
        programs = Path(os.environ[variable]) / "Microsoft/Windows/Start Menu/Programs"
        shortcut = programs / "SilverPalaceLauncherCN/白银之城.lnk"
        if not shortcut.is_file():
            continue
        try:
            shell = win32com.client.Dispatch("WScript.Shell")
            return Installation.from_path(Path(shell.CreateShortcut(str(shortcut)).TargetPath))
        except (ValueError, OSError, pywintypes.com_error):
            continue
    return None
