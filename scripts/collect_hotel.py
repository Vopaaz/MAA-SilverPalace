import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "runtime" / "hotel-tools"))

from scripts.hotel_lab.capture import main as capture
from scripts.hotel_lab.review import review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="希尔伯特旅馆离线数据工具")
    parser.add_argument("--review", action="store_true", help="仅查看本地样本覆盖情况")
    parser.add_argument("--propose", action="store_true", help="离线生成待复核的门槛候选框")
    options = parser.parse_args()
    try:
        import PIL.Image
    except ImportError:
        sys.exit("需要安装采集依赖，请参阅 Northstar.md。")
    try:
        if options.review or options.propose:
            review(options.propose)
        else:
            capture()
    except Exception as error:
        sys.exit(f"采集已停止。{error}")
