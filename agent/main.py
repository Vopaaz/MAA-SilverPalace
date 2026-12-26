import sys
from pathlib import Path

from maa.agent.agent_server import AgentServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from silverpalace.actions import COLLECTION_ACTIONS, GameAction
from silverpalace.windows import enable_dpi_awareness


def main(identifier: str) -> None:
    enable_dpi_awareness()
    action = GameAction()
    for name in ("StartGame", *COLLECTION_ACTIONS, "RunTraining", "RunCoffeeWorkshop", "RunHotel", "CloseGame"):
        if not AgentServer.register_custom_action(name, action):
            raise RuntimeError(f"无法注册动作 {name}")
    if not AgentServer.start_up(identifier):
        raise RuntimeError("无法连接 MXU 的 MaaFramework 实例")
    try:
        AgentServer.join()
    finally:
        AgentServer.shut_down()


if __name__ == "__main__":
    main(sys.argv[1])
