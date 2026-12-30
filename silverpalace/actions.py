import json
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import pythoncom
import win32event
from maa.context import Context
from maa.custom_action import CustomAction

from .coffee_workshop import CoffeeOptions
from .connection import ReconnectTimeout
from .core import GameSession
from .hotel.options import HotelOptions
from .installation import Installation, detect_installation
from .navigation import RecoveredTaskFailure, UnrecoveredTaskFailure
from .training_options import TrainingOptions
from .windows import find_running_installation


COLLECTION_ACTIONS: dict[str, Callable[[GameSession], None]] = {
    "CollectPropertyIncome": lambda session: session.collect_property_income(),
    "CollectWarrantRewards": lambda session: session.collect_warrant_rewards(),
    "CollectCityRoamingRewards": lambda session: session.collect_city_roaming_rewards(),
    "CollectMailRewards": lambda session: session.collect_mail_rewards(),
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
        self.blocking_task: str | None = None
        self.stop_pending = False

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        name = argv.custom_action_name
        try:
            if self.stop_pending:
                self.stop_pending = False
                raise RuntimeError("上项失败后未能确认主世界，已停止后续任务。")
            if self.blocking_task and name not in ("StartGame", self.blocking_task):
                raise RuntimeError("本轮任务已停止，已跳过后续任务。")
            with reserve_game():
                self.execute(context, name, json.loads(argv.custom_action_param))
            self.blocking_task = None
            return True
        except RecoveredTaskFailure as error:
            self.blocking_task = None
            report_progress(str(error))
            return False
        except (UnrecoveredTaskFailure, ReconnectTimeout) as error:
            self.blocking_task = name
            self.stop_pending = True
            report_progress(str(error))
            return False
        except InterruptedError:
            self.blocking_task = name
            return False
        except Exception as error:
            self.blocking_task = self.blocking_task or name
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
        elif name in COLLECTION_ACTIONS or name in ("RunTraining", "RunCoffeeWorkshop", "RunHotel"):
            install = self.installation or find_running_installation()
            if not install:
                raise RuntimeError("游戏未运行，请先启动游戏并进入主世界。")
            session = self.create_session(context, install)
            if name == "RunTraining":
                data = context.get_node_data(name) or {}
                session.run_training(TrainingOptions.from_params(data.get("attach", {})))
            elif name == "RunCoffeeWorkshop":
                data = context.get_node_data(name) or {}
                session.run_coffee_workshop(CoffeeOptions.from_params(data.get("attach", {})))
            elif name == "RunHotel":
                data = context.get_node_data(name) or {}
                session.run_hotel(HotelOptions.from_params(data.get("attach", {})))
            else:
                COLLECTION_ACTIONS[name](session)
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
