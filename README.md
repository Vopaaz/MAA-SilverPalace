# MAA-SilverPalace

白银之城国服 PC 端助手。使用与 MaaEnd 相同的 [MXU 桌面前端](https://github.com/MaaXYZ/MXU) 管理实例、任务列表和配置，由 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 和 Python Agent 执行各项任务。

## 运行

1. 在 Windows x64 上安装 Python 3.11 x64，确保 `python` 命令可用。通过国服启动器完成游戏安装、更新和首次登录。
2. 首次使用双击 [setup.cmd](setup.cmd)。脚本在项目内创建虚拟环境，安装固定版本的 Python 依赖，下载并校验 [MXU v2.14.0-beta.1](https://github.com/MaaXYZ/MXU/releases/tag/v2.14.0-beta.1)、[MaaFramework v6.1.0-rc.1](https://github.com/MaaXYZ/MaaFramework/releases/tag/v6.1.0-rc.1) 和 [中文 OCR 模型](https://github.com/MaaXYZ/MaaCommonAssets/tree/dabcd4681ac990dc4361de26416d986abd80e4aa/OCR/ppocr_v5/zh_cn) 的 SHA-256。
3. 双击 [Start.cmd](Start.cmd)，在 Windows 提示时允许管理员权限。MXU 需要与国服游戏相同的权限才能可靠地点击和关闭窗口。
4. 在「核心基础」实例中勾选任务，展开任务行修改选项，点击「开始任务」。MXU 会自动连接并加载资源。右侧默认显示日志，展开日志栏上方的设备区域可查看连接设置和实时截图。

新实例默认只勾选「启动游戏」。可以拖动任务行调整顺序。已有实例保留原来的勾选状态，如果找不到新增的任务，可以从「添加任务」中搜索任务名。

「客户端路径」留空时从开始菜单的「白银之城」快捷方式查找客户端。若自动定位失败，选择国服启动器目录下的 `Silver Palace\SilverPalaceClient.exe`。当前支持启动器与游戏按此目录结构安装。MXU 将实例、任务顺序和选项保存在 `runtime\config\mxu-MAA-SilverPalace.json`。重新运行安装脚本或启动助手会保留已有配置。

## 任务

| 任务 | 行为 |
| --- | --- |
| 启动游戏 | 有游戏窗口时直接接管。未运行时打开官方启动器，识别并点击「开始游戏」。锁定游戏客户区为 1920 × 1080，识别标题页开始提示和「退出」后点击开始。连续两次看到主世界的「功能轮盘」才算完成。 |
| 领取地产收益 | 默认不勾选，无子选项。可从主世界、主菜单或「城市地产」页开始。领取左上角的累计收益，检查右上角的协助奖励。协助完成时领取奖励并点击「一键协助」开启下一轮，最后返回主世界。 |
| 领取侦探行令奖励 | 默认不勾选，无子选项。可从主世界、主菜单或「侦探行令」的行录、纪事页开始。先领取纪事经验，再领取已解锁的行录奖励，最后返回主世界。遇到需要手动选择奖励的弹窗会停止。 |
| 领取城中漫游奖励 | 默认不勾选，无子选项。可从主世界或「待办事项」页开始。先领取右侧已完成任务的足迹，再领取左侧已解锁的档位奖励，最后返回主世界。 |
| 关闭游戏 | 只向已核对路径和进程的游戏窗口发出正常关闭请求，保留官方启动器。单独执行时优先从正在运行的游戏定位安装目录。默认开启「退出后全屏」，可取消。 |

按预设顺序勾选全部任务时，助手会启动游戏，依次领取地产收益、侦探行令奖励和城中漫游奖励，再关闭游戏。若希望继续游玩，请取消勾选「关闭游戏」。识别失败或中途停止会跳过余下的任务。停止操作不会强制结束游戏。

### 窗口和全屏

「窗口」只有固定的 1080p 选项。启动时通过 Win32 将游戏客户区居中并调整为 1920 × 1080，校验尺寸后才识别游戏画面。启动不修改游戏配置文件，也不依赖启动器转发参数。游戏加载时若变回全屏，助手会重新调整。MaaFramework 将截图等比缩放至 1280 × 720 进行识别。

关闭任务勾选全屏时，确认游戏进程已退出后，仅将 `GameUserSettings.ini` 中的 `FullscreenMode`、`LastConfirmedFullscreenMode`、`PreferredFullscreenMode` 设为 `1`，即[无边框全屏](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/Engine/GameFramework/UGameUserSettings?application_version=5.5)。游戏已关闭时也可单独运行此任务。取消勾选则不写入设置。

### 识别与等待

- 使用国服中文界面和默认 HUD。启动和领奖任务会自动将游戏切到前台，无需手动切换。运行期间请避免移动鼠标或遮挡游戏。助手会在点击前再次确认按钮和窗口，无法取得前台时会停止。
- 地产任务分别检查两项收益。左侧倒计时不影响右侧协助，进行中的协助保持不变。助手只在确认「协助报告」后点击「一键协助」，由游戏分配角色。若中断时仍停在报告页，可单独重跑「领取地产收益」继续。
- 侦探行令使用「纪事」的「一键收取」一次领取各周期的经验，再切换到「行录」检查可领取奖励。没有奖励时跳过，保留红点却无法识别领取按钮时停止。助手不会购买等级或解锁付费行令。
- 城中漫游使用默认快捷键 F2 打开「待办事项」。右侧只点「领取」，不会点「前往」。即使右侧无可领足迹，也会检查左侧 20、40、60、80、100 五档，跳过未解锁或已打勾的奖励。遇到自选或无法确认的弹窗时停止。
- 无法确认领取或续派结果时，任务会停止。请检查游戏画面后再运行。
- 如启动器要求更新、游戏要求重新登录或出现其他弹窗，请手动处理。
- 启动器按钮最多等待 120 秒，游戏窗口最多等待 150 秒，进入主世界最多等待 10 分钟。发出关闭请求后最多等待 45 秒，超时不会强行结束进程或修改显示配置。

## 项目结构

[MaaEnd 的打包流程](https://github.com/MaaEnd/MaaEnd/blob/v3.7.0-beta.2/.github/workflows/install.yml#L333-L366) 将 MXU 作为桌面程序发布，任务由 [Project Interface](https://github.com/MaaEnd/MaaEnd/blob/v3.7.0-beta.2/assets/interface.json) 描述。本项目采用相同的分工。

| 位置 | 用途 |
| --- | --- |
| [assets/interface.json](assets/interface.json) | 声明 Win32 控制器、国服资源、Agent 和任务导入。允许游戏未启动时先连接控制器。 |
| [assets/tasks](assets/tasks) | 定义 MXU 展示的任务、配置项、参数映射和默认预设。所有任务都可单独运行。 |
| [assets/resource/pipeline/Core.json](assets/resource/pipeline/Core.json) | 将入口节点映射到 MaaFramework 自定义动作。 |
| [agent/main.py](agent/main.py) 和 [silverpalace](silverpalace) | 向 MXU 注册动作，通过同一个控制器依次绑定经核验的启动器和游戏窗口，使用 MaaFramework 执行截图、OCR 和点击。 |

修改任务定义时编辑 `assets` 下的源文件，重新打开 `Start.cmd` 即可同步到 `runtime`。本地运行日志位于 `runtime\debug`。默认关闭自动运行、定时检查更新及 Web 服务。

## 离线测试

在仓库根目录运行以下命令。测试使用模拟窗口和临时配置文件。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
