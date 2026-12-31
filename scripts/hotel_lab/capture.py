import time
from datetime import datetime

import numpy as np
import win32gui
from maa.controller import Controller, Win32Controller
from maa.define import LoggingLevelEnum, MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum
from maa.pipeline import JOCR
from maa.resource import Resource
from maa.tasker import Tasker

from silverpalace.windows import TARGET_SIZE, Window, enable_dpi_awareness, find_running_installation, find_window

from .dataset import DATA_ROOT, Recording, SampleLimitReached, Scene, identify_objective, identify_scene


RUNTIME = DATA_ROOT.parent / "runtime"
SESSION_SECONDS = 3600


class HotelReader:
    def __init__(self, controller: Controller) -> None:
        self.resource = Resource()
        self.resource.use_cpu()
        if not self.resource.post_bundle(RUNTIME / "resource").wait().succeeded:
            raise RuntimeError("无法加载游戏识别资源。")
        self.tasker = Tasker()
        if not self.tasker.bind(self.resource, controller):
            raise RuntimeError("无法绑定截图控制器。")

    def read_line(self, image: np.ndarray, region: tuple[int, int, int, int]) -> str:
        result = self.tasker.post_recognition("OCR", JOCR(roi=region, only_rec=True), image).wait().get()
        if not result or not result.nodes or not result.nodes[0].recognition:
            return ""
        fields = result.nodes[0].recognition.all_results
        return "".join(field.text for field in fields if field.score >= 0.55).replace(" ", "")

    def read_scene(self, image: np.ndarray) -> Scene | None:
        self.tasker.clear_cache()
        objective = identify_objective(self.read_line(image, (45, 194, 205, 19)))
        if not objective:
            return None
        wing = self.read_line(image, (30, 150, 220, 33))
        counter = self.read_line(image, (26, 96, 54, 25))
        return identify_scene(wing, counter, objective)


def configure_framework() -> None:
    Tasker.set_stdout_level(LoggingLevelEnum.Error)
    Tasker.set_save_draw(False)
    Tasker.set_save_on_error(False)
    Tasker.set_reco_image_draws(False)
    Tasker.set_reco_image_raw(False)
    Tasker.set_reco_image_cache_limit(4)


def locate_game() -> Window:
    installation = find_running_installation()
    window = find_window(installation) if installation else None
    if not window:
        raise RuntimeError("请先打开白银之城国服客户端，进入游戏后再运行采集。")
    if window.client_size() != TARGET_SIZE:
        raise RuntimeError("请先将游戏客户区设置为 1920 × 1080，再运行采集。")
    return window


def connect_reader(window: Window) -> Win32Controller:
    window.check()
    controller = Win32Controller(window.handle, MaaWin32ScreencapMethodEnum.FramePool,
                                 MaaWin32InputMethodEnum.Null, MaaWin32InputMethodEnum.Null)
    if not controller.set_screenshot_target_short_side(720) or not controller.post_connection().wait().succeeded:
        raise RuntimeError("无法连接游戏窗口，请检查游戏是否可见及运行权限。")
    if controller.info.get("hwnd") != window.handle:
        raise RuntimeError("截图目标与游戏窗口不一致。")
    return controller


def is_active(window: Window) -> bool:
    return (win32gui.GetForegroundWindow() == window.handle and not win32gui.IsIconic(window.handle)
            and window.client_size() == TARGET_SIZE)


def capture_game(window: Window, controller: Controller) -> np.ndarray | None:
    if not is_active(window):
        return None
    job = controller.post_screencap().wait()
    if not is_active(window):
        return None
    if not job.succeeded:
        raise RuntimeError("截图失败，请检查游戏窗口与运行权限。")
    image = job.get()
    if image is None or image.shape != (720, 1280, 3):
        raise RuntimeError("截图尺寸异常，请检查窗口分辨率。")
    return image


def record_session(window: Window, controller: Controller, reader: HotelReader, recording: Recording) -> None:
    started = time.monotonic()
    previous_status = ""
    while time.monotonic() - started < SESSION_SECONDS and win32gui.IsWindow(window.handle):
        now = time.monotonic()
        image = capture_game(window, controller)
        scene = reader.read_scene(image) if image is not None else None
        status = "等待选门或退房" if image is not None else "暂停，等待游戏前台和 1080p 客户区"
        if scene:
            status = f"正在采集 {scene.wing} · {'选门' if scene.objective == 'door' else '退房'}"
            if recording.record(image, scene, round((now - started) * 1000)) and recording.count % 25 == 0:
                print(f"已保存 {recording.count} 张，{recording.size / 1024**2:.1f} MiB")
        if status != previous_status:
            print(f"{status}，已保存 {recording.count} 张")
            previous_status = status
        interval = 0.25 if scene else 0.65
        time.sleep(max(0, interval - (time.monotonic() - now)))


def main() -> None:
    enable_dpi_awareness()
    configure_framework()
    window = locate_game()
    controller = connect_reader(window)
    reader = HotelReader(controller)
    recording = Recording(DATA_ROOT / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    print(f"已连接白银之城。仅截图，鼠标和键盘控制均已关闭。\n保存位置 {recording.folder}")
    print("请切回游戏，手动游玩旅馆。切到其他窗口时暂停截图。")
    print("回本窗口按 Ctrl+C 结束。满 60 分钟、达到采集上限或游戏关闭时自动结束。")
    try:
        record_session(window, controller, reader, recording)
    except KeyboardInterrupt:
        print("已手动停止。")
    except SampleLimitReached as reason:
        print(reason)
    finally:
        print(f"本批共保存 {recording.count} 张，{recording.size / 1024**2:.1f} MiB。")
