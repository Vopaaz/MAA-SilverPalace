import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np


_paused_seconds = ContextVar("paused_seconds", default=0.0)


def monotonic() -> float:
    return time.monotonic() - _paused_seconds.get()


class ReconnectTimeout(ConnectionError):
    pass


@dataclass
class ConnectionMonitor:
    wait: Callable[[float], None]
    report: Callable[[str], None]
    recoveries: int = 0

    def wait_for_connection(
        self, capture: Callable[[], np.ndarray], reconnecting: Callable[[np.ndarray], bool]
    ) -> np.ndarray:
        started = time.monotonic()
        self.report("游戏正在重新连接网络，暂停操作，最多等待 60 秒。")
        clear = False
        try:
            while True:
                remaining = started + 60 - time.monotonic()
                if remaining <= 0 and not clear:
                    raise ReconnectTimeout("游戏网络重连已超时（60 秒），已停止本轮任务。")
                self.wait(0.4 if clear else min(1, remaining))
                image = capture()
                if reconnecting(image):
                    clear = False
                elif clear:
                    self.recoveries += 1
                    self.report("网络重连提示已消失，正在重新确认游戏画面。")
                    return image
                else:
                    clear = True
        finally:
            _paused_seconds.set(_paused_seconds.get() + time.monotonic() - started)
