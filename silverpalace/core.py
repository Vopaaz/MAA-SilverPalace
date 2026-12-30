from collections.abc import Callable
from dataclasses import dataclass
from time import sleep

from maa.context import Context

from .city_roaming import CityRoamingRewards
from .coffee_workshop import CoffeeOptions, CoffeeWorkshop
from .combat import Combat
from .connection import ConnectionMonitor, monotonic
from .display import set_fullscreen
from .hotel.options import HotelOptions
from .hotel.task import Hotel
from .installation import Installation
from .mail import MailRewards
from .navigation import GameNavigator, RecoveredTaskFailure
from .property_income import PropertyIncome
from .title import WAKE_POINT, TitleWake, has_title_notice
from .training import Training
from .training_options import TrainingOptions
from .training_route import TrainingRoute
from .vision import CaptureError, Point, Screen
from .warrant import WarrantRewards
from .windows import (
    RECOGNITION_SIZE,
    TARGET_SIZE,
    ProcessQueryError,
    Window,
    find_window,
    game_running,
    start_launcher,
)


@dataclass
class GameSession:
    install: Installation
    context: Context
    report: Callable[[str], None]

    def wait(self, seconds: float = 0) -> None:
        deadline = monotonic() + seconds
        while not self.context.tasker.stopping:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            sleep(min(remaining, 0.2))
        raise InterruptedError("任务已停止")

    def start(self) -> None:
        self.wait()
        if not game_running(self.install):
            self.launch_from_button()
        self.report("正在连接游戏窗口")
        game = self.wait_for_window(150)
        if not game:
            raise TimeoutError("未找到游戏窗口，请检查启动器是否提示更新或登录。")
        self.enter_world(game)

    def create_navigator(self) -> GameNavigator:
        self.wait()
        game = find_window(self.install)
        if not game:
            raise RuntimeError("未找到白银之城窗口，请先进入主世界。")
        return GameNavigator(self.connect_game(game), self.wait)

    def collect_property_income(self) -> None:
        navigator = self.create_navigator()
        task = PropertyIncome(navigator, self.report)
        navigator.run_with_recovery(task.collect, task.is_property_page, self.report, retry_collection=True)

    def collect_warrant_rewards(self) -> None:
        navigator = self.create_navigator()
        task = WarrantRewards(navigator, self.report)
        navigator.run_with_recovery(task.collect, task.has_title, self.report, retry_collection=True)

    def collect_city_roaming_rewards(self) -> None:
        navigator = self.create_navigator()
        task = CityRoamingRewards(navigator, self.report)
        navigator.run_with_recovery(task.collect, task.is_roaming, self.report, retry_collection=True)

    def collect_mail_rewards(self) -> None:
        navigator = self.create_navigator()
        task = MailRewards(navigator, self.report)
        navigator.run_with_recovery(task.collect, task.has_title, self.report, retry_collection=True)

    def run_coffee_workshop(self, options: CoffeeOptions) -> None:
        navigator = self.create_navigator()
        task = CoffeeWorkshop(navigator, self.report)
        navigator.run_with_recovery(lambda: task.run(options), task.route.is_recoverable, self.report)

    def run_hotel(self, options: HotelOptions) -> None:
        navigator = self.create_navigator()
        task = Hotel(navigator, self.report)
        self.run_combat_task(navigator, task, lambda: task.run(options))

    def run_training(self, options: TrainingOptions) -> None:
        navigator = self.create_navigator()
        task = Training(navigator, self.report)
        self.run_combat_task(navigator, task, lambda: task.run(options))

    def run_combat_task(self, navigator: GameNavigator, task: Hotel | Training, run: Callable[[], None]) -> None:
        try:
            navigator.run_with_recovery(run, task.is_recoverable_page, self.report)
        except RecoveredTaskFailure:
            task.combat.restore_pending()
            raise

    def launch_from_button(self) -> None:
        if not find_window(self.install, launcher=True):
            self.report("正在打开国服启动器")
            start_launcher(self.install)
        self.report("等待启动器显示「开始游戏」")
        deadline = monotonic() + 120
        screen = None
        while monotonic() < deadline:
            self.wait(0.7)
            if game_running(self.install):
                return
            launcher = find_window(self.install, launcher=True)
            if not launcher:
                continue
            try:
                if not screen or screen.window != launcher:
                    screen = Screen(launcher, self.context)
                point = screen.find_launch_button()
            except CaptureError:
                screen = None
                continue
            if point:
                self.wait()
                if not game_running(self.install):
                    screen.click(point)
                    self.report("已点击「开始游戏」")
                return
        raise TimeoutError("未识别到「开始游戏」，请先在官方启动器中完成更新。")

    def wait_for_window(self, timeout: float) -> Window | None:
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            self.wait()
            window = find_window(self.install)
            if window:
                return window
            self.wait(0.5)
        return None

    def bind_game(self, game: Window) -> Screen:
        return Screen(game, self.context, ConnectionMonitor(self.wait, self.report))

    def connect_game(self, game: Window) -> Screen:
        game.restore()
        for attempt in range(5):
            self.wait()
            if game.client_size() != TARGET_SIZE:
                game.resize_game()
                self.wait(1)
            if game.client_size() == TARGET_SIZE:
                try:
                    screen = self.bind_game(game)
                    if screen.capture().shape[:2] == RECOGNITION_SIZE[::-1]:
                        self.report("已连接游戏，客户区为 1920 × 1080")
                        return screen
                except CaptureError:
                    if attempt == 4:
                        raise
            self.wait(0.5)
        raise RuntimeError("无法将游戏客户区调整到 1920 × 1080，已停止操作。")

    def enter_world(self, game: Window) -> None:
        screen = self.connect_game(game)
        navigator = GameNavigator(screen, self.wait)
        navigator.wait_for_foreground(self.report)
        pending_restore = Combat(navigator, self.report).read_original_mode()
        self.report("等待标题界面或主世界")
        wake = TitleWake(self.wait, self.report)
        deadline = monotonic() + 600
        clicks = 0
        world_frames = 0
        while monotonic() < deadline:
            self.wait(0.8)
            try:
                image = screen.capture() if game.client_size() == TARGET_SIZE else None
            except CaptureError:
                image = None
            if image is None or image.shape[:2] != RECOGNITION_SIZE[::-1]:
                wake.reset_idle()
                screen = self.connect_game(game)
                navigator = GameNavigator(screen, self.wait)
                world_frames = 0
                continue
            if screen.in_world(image):
                wake.reset_idle()
                world_frames += 1
                if world_frames >= 2:
                    self.report("已确认进入主世界")
                    Combat(navigator, self.report).restore_pending()
                    return
                continue
            world_frames = 0
            point = screen.find_start_button(image)
            if point:
                wake.reset_idle()
                if self.click_start(screen, point, clicks):
                    clicks += 1
            elif not clicks:
                if pending_restore and TrainingRoute(navigator, self.report).leave_interrupted_map(image):
                    pending_restore = None
                    continue
                wake.observe(screen, image, monotonic())
        raise TimeoutError("等待主世界超时，请检查是否有登录、更新或其他提示。")

    def click_start(self, screen: Screen, point: Point, clicks: int) -> bool:
        if clicks >= 3:
            raise RuntimeError("多次确认开始提示后仍停留在标题界面，请检查游戏登录状态。")
        use_center = clicks == 1
        self.wait()
        if not screen.window.hover_game_point(WAKE_POINT if use_center else point):
            self.report("标题页按钮被遮挡或窗口未就绪，正在重试")
            self.wait(4)
            return False
        self.wait(0.4)
        confirmed = self.confirm_title(screen)
        if not confirmed:
            return False
        if use_center:
            self.report("仍在标题页，正在重新激活游戏窗口")
            if not screen.window.reactivate():
                return False
            self.wait(1.2)
            if not self.confirm_title(screen):
                return False
        self.wait()
        target = WAKE_POINT if use_center else confirmed
        if screen.window.get_visible_game_point(target) is None:
            return False
        screen.click(target)
        self.report("已点击标题页开始按钮，等待进入主世界")
        self.wait(6)
        return True

    def confirm_title(self, screen: Screen) -> Point | None:
        if screen.window.client_size() != TARGET_SIZE:
            return None
        try:
            image = screen.capture()
        except CaptureError:
            return None
        if image.shape[:2] != RECOGNITION_SIZE[::-1]:
            return None
        button = screen.find_start_button(image)
        if not button or has_title_notice(screen.read(image, (0, 0, *RECOGNITION_SIZE))):
            return None
        return button

    def close(self, fullscreen: bool) -> None:
        self.wait()
        if game_running(self.install):
            game = self.wait_for_window(20)
            if game:
                self.bind_game(game).capture()
                self.wait()
                game.request_close()
                self.report("已请求游戏正常退出")
            self.wait_for_exit()
        else:
            self.report("游戏未运行")
        self.wait()
        if fullscreen:
            if game_running(self.install):
                raise RuntimeError("游戏仍在运行，已跳过全屏设置。")
            set_fullscreen(self.install.settings)
            self.report("已设为全屏，下次启动游戏时生效")

    def wait_for_exit(self) -> None:
        deadline = monotonic() + 45
        while monotonic() < deadline:
            try:
                if not game_running(self.install):
                    self.report("游戏已退出")
                    return
            except ProcessQueryError:
                pass
            self.wait(0.5)
        raise TimeoutError("未能确认游戏退出，请检查游戏窗口和运行权限。未修改显示设置。")
