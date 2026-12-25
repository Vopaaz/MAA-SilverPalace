import re
from collections.abc import Callable
from dataclasses import dataclass

from .coffee_orders import CoffeeOrders
from .coffee_rewards import MAX_SHARES, POINTS_PER_SHARE, CoffeeRewards
from .coffee_route import CoffeeRoute
from .navigation import GameNavigator


@dataclass(frozen=True)
class CoffeeOptions:
    limit: int | None

    @classmethod
    def from_params(cls, options: dict) -> "CoffeeOptions":
        value = options.get("limit") if isinstance(options, dict) else None
        if type(value) is int and value == 0:
            return cls(None)
        if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,8}", value):
            return cls(int(value))
        raise ValueError("咖啡工坊的空闲行程用量无效。")

    def budget(self, balance: int) -> int:
        points = min(balance, self.limit) if self.limit is not None else balance
        return points - points % POINTS_PER_SHARE


class CoffeeWorkshop:
    def __init__(self, navigator: GameNavigator, report: Callable[[str], None]):
        self.navigator = navigator
        self.report = report
        self.route = CoffeeRoute(navigator, report)
        self.orders = CoffeeOrders(navigator, report)
        self.rewards = CoffeeRewards(navigator, report)

    def run(self, options: CoffeeOptions) -> None:
        if not self.route.open():
            return
        balance = self.navigator.wait_for(self.route.balance, "未能读取空闲行程。")
        remaining = options.budget(balance)
        if not remaining:
            self.report("可用空闲行程不足一份，已跳过咖啡工坊")
        while remaining >= POINTS_PER_SHARE:
            if not self.route.select_peak():
                self.report("峰值营业暂不可用，已跳过咖啡工坊")
                break
            cost = self.run_round(remaining)
            if not cost:
                self.route.leave()
                raise RuntimeError("本局未获得营业奖励，停止重复营业。")
            remaining -= cost
            self.report(f"本次咖啡工坊已使用 {options.budget(balance) - remaining} 点空闲行程")
        self.route.leave()
        self.report("已从咖啡工坊返回主世界")

    def run_round(self, remaining: int) -> int:
        balance = self.navigator.wait_for(self.route.balance, "无法确认本轮空闲行程。")
        shares = min(MAX_SHARES, min(balance, remaining) // POINTS_PER_SHARE)
        if not shares:
            raise RuntimeError("可用空闲行程已改变。")
        self.route.start()
        self.orders.play(shares, self.rewards.is_summary)
        offer = self.rewards.advance()
        spent = self.rewards.claim(offer, min(remaining, balance)) if offer else 0
        self.navigator.wait_for(lambda image: self.route.is_workshop(image) or None, "结算后未返回咖啡工坊。", 20)
        return spent
