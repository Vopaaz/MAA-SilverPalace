import json
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import pythoncom
import win32event
from maa.context import Context
from maa.custom_action import CustomAction

from .core import GameSession
from .installation import Installation, detect_installation
from .windows import find_running_installation


COLLECTION_ACTIONS: dict[str, Callable[[GameSession], None]] = {
    "CollectPropertyIncome": lambda session: session.collect_property_income(),
    "CollectWarrantRewards": lambda session: session.collect_warrant_rewards(),
    "CollectCityRoamingRewards": lambda session: session.collect_city_roaming_rewards(),
}


@contextmanager
def reserve_game():
    mutex = win32event.CreateMutex(None, False, r"Local\MAA-SilverPalace.Tasks")
    if win32event.WaitForSingleObject(mutex, 0) == win32event.WAIT_TIMEOUT:
        raise RuntimeError("另一个实例正在运行白银之城任务。")
    try:
        pythoncom.CoInitialize()
        try:
            yield
        finally:
            pythoncom.CoUninitialize()
    finally:
        win32event.ReleaseMutex(mutex)


def report_progress(message: str) -> None:
    print(message, flush=True)


class GameAction(CustomAction):
    def __init__(self):
        super().__init__()
        self.installation: Installation | None = None
        self.unfinished_task: str | None = None

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        name = argv.custom_action_name
        try:
            if self.unfinished_task and name not in ("StartGame", self.unfinished_task):
                raise RuntimeError("前一项任务未完成，已跳过后续任务。")
            if name != "CloseGame":
                self.unfinished_task = name
            with reserve_game():
                self.execute(context, name, json.loads(argv.custom_action_param))
            self.unfinished_task = None
            return True
        except InterruptedError:
            return False
        except Exception as error:
            report_progress(str(error) or type(error).__name__)
            if not context.tasker.stopping:
                context.tasker.post_stop()
            return False

    def execute(self, context: Context, name: str, options: dict) -> None:
        if context.tasker.stopping:
            raise InterruptedError()
        if not isinstance(options, dict):
            raise ValueError("任务参数格式错误。")
        if name == "StartGame":
            path = options.get("client_path", "")
            if not isinstance(path, str):
                raise ValueError("客户端路径必须是文本。")
            install = Installation.from_path(Path(path.strip())) if path.strip() else detect_installation()
            self.create_session(context, install).start()
            self.installation = install
        elif name in COLLECTION_ACTIONS:
            install = self.installation or find_running_installation()
            if not install:
                raise RuntimeError("游戏未运行，请先启动游戏并进入主世界。")
            COLLECTION_ACTIONS[name](self.create_session(context, install))
            self.installation = install
        elif name == "CloseGame":
            fullscreen = options.get("fullscreen")
            if not isinstance(fullscreen, bool):
                raise ValueError("退出后设为全屏的选项无效。")
            install = self.installation or find_running_installation() or detect_installation()
            self.create_session(context, install).close(fullscreen)
        else:
            raise ValueError("未知的游戏任务。")

    @staticmethod
    def create_session(context: Context, install: Installation | None) -> GameSession:
        if not install:
            raise ValueError("无法定位白银之城，请检查开始菜单快捷方式或指定客户端路径。")
        return GameSession(install, context, report_progress)
