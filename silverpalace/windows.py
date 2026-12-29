import ctypes
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pywintypes
import winerror
import win32api
import win32con
import win32gui
import win32process
import win32ts

from .installation import CLIENT, SHIPPING, Installation


TARGET_SIZE = (1920, 1080)
RECOGNITION_SIZE = (1280, 720)


class ProcessQueryError(RuntimeError):
    pass


def enable_dpi_awareness() -> None:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def get_process_path(pid: int) -> Path:
    process = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    try:
        size = ctypes.c_ulong(32768)
        path = ctypes.create_unicode_buffer(size.value)
        if not ctypes.windll.kernel32.QueryFullProcessImageNameW(
            ctypes.c_void_p(int(process)), 0, path, ctypes.byref(size)
        ):
            raise ctypes.WinError()
        return Path(path.value)
    finally:
        process.Close()


def list_game_process_paths() -> set[Path]:
    paths = set()
    for _, pid, name, _ in win32ts.WTSEnumerateProcesses(None, 1, 0):
        if name.lower() not in (CLIENT.lower(), SHIPPING.lower()):
            continue
        try:
            paths.add(get_process_path(pid))
        except (pywintypes.error, OSError) as error:
            if error.winerror != winerror.ERROR_INVALID_PARAMETER:
                raise ProcessQueryError(f"无法核实游戏进程，Windows 错误码 {error.winerror}。") from error
    return paths


def game_running(install: Installation) -> bool:
    return not list_game_process_paths().isdisjoint((install.client, install.executable))


def find_running_installation() -> Installation | None:
    installations = set()
    for path in list_game_process_paths():
        if path.name.lower() == CLIENT.lower():
            installations.add(Installation.from_path(path))
        elif len(path.parents) >= 4:
            install = Installation.from_path(path.parents[3] / CLIENT)
            if path == install.executable:
                installations.add(install)
    if len(installations) > 1:
        raise RuntimeError("检测到多个游戏安装目录，请只保留一个运行中的客户端。")
    return next(iter(installations), None)


@dataclass(frozen=True)
class Window:
    handle: int
    pid: int
    path: Path

    def check(self) -> None:
        if not win32gui.IsWindow(self.handle) or win32process.GetWindowThreadProcessId(self.handle)[1] != self.pid:
            raise RuntimeError("游戏或启动器窗口已关闭。")
        if get_process_path(self.pid) != self.path:
            raise RuntimeError("窗口所属进程发生变化，已停止操作。")

    def client_size(self) -> tuple[int, int]:
        self.check()
        return win32gui.GetClientRect(self.handle)[2:]

    def binding_selector(self) -> dict[str, str]:
        self.check()
        window_class = win32gui.GetClassName(self.handle)
        title = win32gui.GetWindowText(self.handle)
        if not window_class or not title:
            raise RuntimeError("游戏窗口尚未就绪。")
        return {
            "class_regex": f"^{re.escape(window_class)}$",
            "window_regex": "^" + re.escape(title).replace(r"\ ", " ") + "$",
        }

    def restore(self) -> None:
        self.check()
        if win32gui.IsIconic(self.handle):
            win32gui.ShowWindow(self.handle, win32con.SW_RESTORE)

    def reactivate(self) -> bool:
        self.check()
        if win32gui.GetForegroundWindow() != self.handle:
            return self.focus_game()
        win32gui.ShowWindow(self.handle, win32con.SW_MINIMIZE)
        self.check()
        win32gui.ShowWindow(self.handle, win32con.SW_RESTORE)
        return self.focus_game()

    def focus_game(self) -> bool:
        self.restore()
        foreground = win32gui.GetForegroundWindow()
        if foreground == self.handle:
            return True
        try:
            if foreground and win32gui.GetAncestor(foreground, win32con.GA_ROOTOWNER) == self.handle:
                return False
            flags = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
            win32gui.SetWindowPos(self.handle, win32con.HWND_TOP, 0, 0, 0, 0, flags)
            win32gui.SetForegroundWindow(self.handle)
            win32gui.SendMessageTimeout(self.handle, win32con.WM_NULL, 0, 0, win32con.SMTO_ABORTIFHUNG, 500)
        except pywintypes.error:
            return False
        self.check()
        return win32gui.GetForegroundWindow() == self.handle

    def get_visible_game_point(self, point: tuple[int, int]) -> tuple[int, int] | None:
        if self.client_size() != TARGET_SIZE:
            return None
        return self.visible_point(point, RECOGNITION_SIZE, TARGET_SIZE)

    def visible_point(
        self, point: tuple[int, int], image_size: tuple[int, int], client_size: tuple[int, int]
    ) -> tuple[int, int] | None:
        if win32gui.GetForegroundWindow() != self.handle:
            return None
        x = round(point[0] * client_size[0] / image_size[0])
        y = round(point[1] * client_size[1] / image_size[1])
        position = win32gui.ClientToScreen(self.handle, (x, y))
        return position if win32gui.WindowFromPoint(position) == self.handle else None

    def hover_game_point(self, point: tuple[int, int]) -> bool:
        if not self.focus_game():
            return False
        position = self.get_visible_game_point(point)
        if position is None:
            return False
        win32api.SetCursorPos(position)
        return True

    def resize_game(self) -> None:
        self.restore()
        if win32gui.GetWindowPlacement(self.handle)[1] == win32con.SW_SHOWMAXIMIZED:
            win32gui.ShowWindow(self.handle, win32con.SW_RESTORE)
        current_width, current_height = self.client_size()
        left, top, right, bottom = win32gui.GetWindowRect(self.handle)
        width = TARGET_SIZE[0] + right - left - current_width
        height = TARGET_SIZE[1] + bottom - top - current_height
        monitor = win32api.MonitorFromWindow(self.handle, win32con.MONITOR_DEFAULTTONEAREST)
        x, y, end_x, end_y = win32api.GetMonitorInfo(monitor)["Monitor"]
        win32gui.SetWindowPos(
            self.handle, 0, (x + end_x - width) // 2, (y + end_y - height) // 2,
            width, height, win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE,
        )

    def request_close(self) -> None:
        self.check()
        if not ctypes.windll.user32.PostMessageW(ctypes.c_void_p(self.handle), win32con.WM_CLOSE, 0, 0):
            raise RuntimeError("无法请求游戏退出，请以管理员身份运行助手。")


def find_window(install: Installation, *, launcher: bool = False) -> Window | None:
    windows = []

    def inspect_window(handle, _):
        if not win32gui.IsWindowVisible(handle):
            return
        title = win32gui.GetWindowText(handle).strip()
        if title != ("白银之城" if launcher else "SilverPalace"):
            return
        kind = win32gui.GetClassName(handle)
        if not (kind.startswith("Qt") if launcher else kind == "UnrealWindow"):
            return
        pid = win32process.GetWindowThreadProcessId(handle)[1]
        path = get_process_path(pid)
        matches = install.owns_launcher(path) if launcher else path == install.executable
        if matches:
            windows.append(Window(handle, pid, path))

    win32gui.EnumWindows(inspect_window, None)
    if len(windows) > 1:
        raise RuntimeError("找到多个白银之城窗口，请只保留一个。")
    return next(iter(windows), None)


def start_launcher(install: Installation) -> None:
    os.startfile(install.launcher, arguments="--from-startmenu", cwd=install.launcher.parent)
