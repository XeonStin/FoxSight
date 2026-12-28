# FoxSight · 狐瞳

**用 Windows 常见摄像头或 PS3 Eye 转头看六点、低头看仪表。** FoxSight 是面向 DCS World 等飞行模拟器的无标记头部跟踪器。不需要帽夹、反光贴或红外灯。它在本机 CPU 上估计头部朝向，通过 UDP 把偏航和俯仰交给 [opentrack](https://github.com/opentrack/opentrack) 映射到游戏。

**Windows 11 x64 · 内置 / USB 相机或 PS3 Eye · 2DoF · 默认 One Euro**　|　[飞行速查](Flight.txt) · [相机适配](camera.md) · [模型与许可](models/models.md)

只跟踪头部，不跟踪眼球。飞行模式不输出滚转或平移，不能用身体前倾来放大仪表。

## 下载便携版（推荐）

1. 打开 [GitHub Releases](https://github.com/XeonStin/FoxSight/releases/latest)，下载 **`FoxSight-v0.2.0-Windows-x64.zip`**。
2. 完整解压到可写目录，例如 `C:\FoxSight`，不要在压缩包里直接运行。
3. 双击 **`FoxSight.exe`**。Windows x64 只打包飞行版，已包含 CPU 推理运行库、模型和必要组件；**无需安装 Python，无需运行 `Setup.cmd`，也无需下载模型**。

便携版的设置保存在 `%LOCALAPPDATA%\FoxSight\flight-settings.json`；从源码运行时仍保存在项目根目录的 `flight-settings.json`，旧配置继续兼容。

**opentrack 需要另外安装**，用来把 UDP 数据映射到游戏。**只有 PS3 Eye 才需要 opentrack 自带的相机助手**（`ps3eye-subprocess.exe` 与 `libusb-1.0.dll`）；普通内置或 USB 相机不需要 helper。实验与评测工具只在源码中提供，不包含在便携包里。

## 第一次进入座舱

1. **安装 [opentrack](https://github.com/opentrack/opentrack/releases)。** 已验证 2026.1.0。在配置菜单打开配置目录（通常为“文档\opentrack-2.3”），把 [DCS-FoxSight.ini](DCS-FoxSight.ini) **复制**进去。如果已有同名自定义配置，不要覆盖；列表未刷新时重开 opentrack。若使用 PS3 Eye，还要按 [camera.md](camera.md) 准备 WinUSB 视频接口和 opentrack `modules` 下的相机助手。
2. **打开 `FoxSight.exe`，选择摄像头。** 在摄像头下拉框选择要用的设备；插拔后点 **刷新**。设备通常会按 **DirectShow** 和 **Media Foundation** 两种采集方式分别列出，直接选择所需条目；一种方式打不开或异常时改选另一种。已保存的设备未连接时会标为“（未连接）”，不会擅自切换。跟踪中会锁定当前摄像头，停止后才能切换，选择会自动记住。
3. **点击“开启摄像头”。** 界面会显示实际分辨率和帧率。预热完成后，以平时的坐姿正视屏幕，按 **Ctrl+Alt+F8**，保持静止约两秒。每次开启都要校准；显示“跟踪中”才会发送数据。
4. **在 opentrack 核对。** 选中 `DCS-FoxSight.ini`，核对下表，点击 opentrack 的 **Start**。查看 **Raw tracker data** 和 **Game data**：头向右转时偏航为正，低头时俯仰为正。若方向相反，先停止 FoxSight，再切换相应轴的反向开关，勿在两边同时反转。
5. **进入 DCS 座舱。** 保持跟踪，在地面确认视角。**最小化 FoxSight** 可停止绘制预览，跟踪和输出继续运行。日常飞行不需要开实验室。

| opentrack 设置 | 推荐值 |
| --- | --- |
| Input | UDP over network，端口 `4242`，附加旋转为 0 |
| Output | freetrack 2.0 Enhanced |
| Filter | None 或留空，避免再次滤波 |
| 轴来源 | Yaw → Yaw、Pitch → Pitch；Roll、X、Y、Z 禁用 |
| 自动居中 | 关闭启动时居中，使用 FoxSight 回中 |

示例映射将 15° 真实偏航放大到约 39°，45° 放大到 180°；15° 俯仰对应约 36°，30° 对应 90°。这是**曲线设定**，不是跟踪范围保证。看仪表时过于灵敏就降低 Mapping 曲线靠近中心部分的斜率；转头看不到身后则调整外段。已有可用的 UDP 配置可以继续使用。

## 相机与采集

- **支持范围**：面向 Windows 能正常提供视频流的常见笔记本内置相机和 USB 相机（如普通 UVC 相机）。不承诺所有专有设备、虚拟相机或网络流；具体限制见 [camera.md](camera.md)。
- **选择与刷新**：设备按名称列出，枚举过程不会打开视频流；只打开选中的设备，不会逐个试开，设备消失时也不会擅自切换到其他相机。插拔后手动刷新并重新选择。
- **DirectShow 与 Media Foundation**：默认优先 DirectShow；兼容性不佳时可手动选择 Media Foundation 采集方式，不能保证所有设备在两种方式下都可用。
- **自动曝光**：普通相机的曝光和增益沿用 Windows 驱动自动控制，FoxSight 不写入 PS3 Eye 的手动预设。PS3 Eye 仍走专用路径，预热后按手动预设锁定曝光与增益，白平衡保持自动。
- **画面**：优先请求 640×480；宽屏等非 4:3 画面会等比缩放后居中裁切为 640×480 灰度，不拉伸、不增加额外推理。界面显示实际分辨率和帧率。
- **帧率**：目标 60 FPS；驱动只能提供较低帧率时自动回退到实际帧率。帧率较低时，回中会延长采样（有界），UDP 插值的回看延时也会随实际帧间隔相应延长，因此响应和回中会比 60 FPS 慢。
- **异常处理**：权限不足、设备被占用、断开或超时会提示错误并释放相机，不会自动切换设备。

## 飞行控制

| 操作 | 效果 |
| --- | --- |
| `Ctrl+Alt+F8` | 首次校准约 2 秒，之后回中约 0.45 秒（60 FPS 时；低帧率会相应延长）。重校失败保留旧零位。 |
| `Ctrl+Alt+F9` | 暂停 / 恢复。暂停时保持视角，仍然读取相机；回中前先恢复。 |
| 摄像头下拉框 / 刷新 | 跟踪中锁定设备；停止后可切换。普通相机可选择 DirectShow 或 Media Foundation 条目。 |
| 滤波下拉框 | 飞行中可切换七档。首次使用默认 **One Euro · 平衡**，已有设置优先。 |
| 停止并释放相机 | 结束跟踪，正常停止时向 opentrack 发送归零包。 |

短暂失跟时先保持约 0.30 秒，之后用约 0.65 秒回中，重新捕获时平滑过渡。快捷键冲突时可用窗口按钮。校准只设定正前方，**不会自动改变滤波参数**。

## 常见问题

- **双击没有窗口**：确认已完整解压，`FoxSight.exe` 旁边有配套文件和目录，不要在压缩包内运行。源码运行需先成功执行 `Setup.cmd`，并可在项目目录的 PowerShell 运行 `.\.venv\Scripts\python.exe -X utf8 cockpit.py` 查看错误。不要在同一环境混装多个 ONNX Runtime 变体。
- **相机列表为空、打不开或没有画面**：确认 Windows 相机隐私权限已允许桌面应用访问，关闭其他占用摄像头的软件，重新插拔后点 **刷新**，再分别尝试 DirectShow 与 Media Foundation。不能保证所有设备都受支持。若选的是 PS3 Eye，还需确认视频接口为 WinUSB 且 helper 完整。
- **找不到 PS3 Eye 助手（仅 PS3 Eye）**：默认路径为 `%ProgramFiles(x86)%\opentrack\modules\ps3eye-subprocess.exe`，同目录需要 `libusb-1.0.dll`。非标准安装可在 PowerShell 中设置 `$env:FACE_TRACKER_PS3EYE_HELPER = 'C:\实际安装目录\modules\ps3eye-subprocess.exe'`，再从同一窗口启动 `FoxSight.exe`（源码则运行 `.\Flight.cmd`）。保留助手与 DLL 的原有目录结构。普通内置或 USB 相机不需要 helper。
- **相机被占用、断开或超时**：停止实验室预览、另一个 FoxSight 或其他摄像头程序；重新连接后刷新并重新选择。PS3 Eye 还需要 opentrack 输入选 UDP，不能同时选 PS3 Eye 或占用其共享内存的采集程序。
- **校准失败或频繁丢脸**：改善正面照明，让眼角、嘴角和下巴入镜。普通相机应确认画面不过暗（自动曝光由驱动决定）；PS3 Eye 预热后使用固定曝光和增益预设，不会按房间自动优化。静止两秒重试。
- **显示已发，但 opentrack 不动**：UDP 没有接收确认。检查两端端口一致、接收端已 Start。FoxSight 只发送到 `127.0.0.1`；接收端可能监听其他网卡，无需公网开放或路由器端口转发。
- **opentrack 有数据但 DCS 不动**：先检查 Game data 和输出协议，再保持跟踪重启游戏。若程序意外退出导致视角停在原处，先停止 opentrack。
- **微调反应偏慢**：One Euro 着重压低低速抖动，极小动作可能被削弱。可对比“双低通门控 · 飞行”。快速横转同时轻微点头也可能触发俯仰保护。
- **帧率低或画面反应慢**：界面显示的是实际采集帧率。目标为 60 FPS，但设备或驱动只能提供较低帧率时会回退；此时回中采样和 UDP 插值延时都会相应延长。最小化窗口可停止预览绘制，退出其他高占用程序后再试。

## 性能与信号处理

YuNet 低频定位人脸，OpenSeeFace 在 CPU 上周期性更新关键点。帧间用局部双向 LK 光流跟踪，选取 9 个点求解 PnP，再相对中立头位提取角度。相机内参和脸模为近似值，身体平移、遮挡或大角度侧脸仍可能造成误差。

七档共用偏航与俯仰联合启停、光流方向辅助、快速横转俯仰保护和急停保持。正常跟踪时限制合成角速度，提速时限制加速度和加加速度；停止和反向优先，不强制滑行。限制作用于 opentrack 映射前的角度。改进版 One Euro 在约 60 FPS 的低速运动中用三帧均值削弱周期性纹波，快速转动时提高响应。

**窗口显示实际处理帧率（目标 60 FPS），UDP 目标 120 Hz。** 60 FPS 时发送线程回看约 23 ms，在相邻姿态之间线性插值，不额外推理，没有新样本时保持最新值。相机帧率较低时，回看延时随实际帧间隔相应延长（有界），不会外推越过停止点。每包 48 字节，六个小端 `float64`：`0, 0, 0, Yaw, Pitch, 0`，角度单位为度。

以下仅为**既有 PS3 Eye 旧数据**，不代表通用相机、低帧率或便携版的实测结果：在 Ryzen 9 7940HX 上用约一分钟的 640×480 PS3 Eye 录像按原时间戳回放，One Euro 飞行链路测得约 60.02 FPS、120 Hz 本机 UDP，测试进程约占 0.18 个逻辑核、常驻内存约 100 MiB。该数字包含解码和回环接收，不含摄像头助手、预览、opentrack 和 DCS。**23 ms 是插值缓冲，不是摄像头到游戏画面的总延迟**。其他相机、驱动、负载和机器上的表现未作同等实测，实际取决于设备、光线和系统。

## 可选：录像实验室与测试（仅源码）

实验室与评测工具只在源码中提供，便携包不包含。源码运行需要 Windows 11 x64、[Python 3.11 x64](https://www.python.org/downloads/release/python-3119/)（使用 Windows 64 位安装器，保留 `pip`、`py` 启动器和 Tcl/Tk），以及仓库附带的模型：

1. 在 GitHub 选择 **Code → Download ZIP**，完整解压到可写目录，例如 `C:\FoxSight`。不要在压缩包里直接运行。
2. 双击 `Setup.cmd`。脚本在项目内创建 `.venv`、校验资源与模型、联网安装 [Python 依赖](requirements.txt) 并检查运行环境。看到 `FoxSight is ready` 即可关闭。它不会安装驱动、打开摄像头或覆盖 opentrack 配置。
3. 飞行双击 `Flight.cmd`，实验室双击 `Start.cmd`。源码设置仍保存在项目根目录 `flight-settings.json`，旧配置继续兼容。

实验室支持选择相机。点击 **开启预览 → 校准 → 开始录制**，跟随提示完成约 60 秒动作；录像和帧时间戳按实际采集帧率记录。可按时间戳回放，或选 **分析四组配置** 比较 OpenSeeFace / MediaPipe 与 CPU / DirectML。建议退出游戏后再跑离线分析。实验室保留三轴旋转用于研究，不会改变飞行输出。

在项目目录用 PowerShell 运行以下检查，不会打开摄像头：

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_tracker test_flight test_cameras test_picker
.\.venv\Scripts\python.exe models\scripts\download_models.py --check
.\.venv\Scripts\python.exe smoke.py models\testdata\astronaut.png
```

最后一项使用公开测试图片离线检查四种模型/后端组合，需要可用的 DirectML 设备；它不打开摄像头。飞行模式与便携包不要求使用独立显卡。

### 比较自己的录像

既有 `sessions/` 与以往评测数据来自 **PS3 Eye 640×480 旧录制**；以下比较方法可继续使用，但旧结果只代表 PS3 Eye 数据，不应解释为通用相机、低帧率或便携包的性能结论。用通用相机新建的录制会按实际帧率记录时间戳。

以下示例里的 `录制目录` 和 `analysis-示例` 请换成实验室实际生成的文件夹名。使用新的结果目录，避免覆盖旧报告。

```powershell
$python = '.\.venv\Scripts\python.exe'
$session = '.\sessions\录制目录'
& $python filter_compare.py --source "$session\analysis-示例\osf-cpu\angles.csv" --out "$session\filters-01"
& $python stability_compare.py --recording $session --out "$session\flight-01"
```

第一条比较独立滤波器，第二条从 `raw.avi` 和 `frames.csv` 重算完整飞行控制器，不需要先跑第一条。评估自定义动作时，用 `--help` 查看静止、运动和急停区间的参数。不要把没有回正的片尾当作静止样本。相对原始姿态的滞后不代表真实角度误差。

### 从源码构建便携版

仅开发者需要这一步。使用带 Tcl/Tk 的 64 位 Python 3.11，在 Windows 项目根目录执行 `py -3.11 build_portable.py`。脚本在 `build/venv` 安装 [构建依赖](requirements-build.txt)，重新生成飞行版目录，校验模型、运行 `FoxSight.exe --self-test`（不打开摄像头），将 ZIP 写入 `dist/`，并在 `build/SHA256SUMS.txt` 输出校验值。构建使用 CPU 版 ONNX Runtime，不要与实验室使用的 DirectML 环境混装。

## 隐私与许可

- 打开窗口不会自动采集；设备枚举也不会打开视频流，只有点击开启后才打开所选相机。飞行模式不录制视频、不采集麦克风；端口、轴方向、滤波和相机选择保存在本地：便携版为 `%LOCALAPPDATA%\FoxSight\flight-settings.json`，源码为项目根目录 `flight-settings.json`。
- 实验室仅源码提供，主动录制后才在 `sessions/` 保存原片、时间戳和分析结果。**清理本次原片** 只会在确认后删除 `raw.avi`，不会删除仍包含人脸的 `overlay.avi` 或姿态数据。不要将整个工作目录公开分享。
- FoxSight 原创代码采用 [MIT](LICENSE)。第三方资源保留各自条款：[YuNet](detector/license/LICENSE)、[OpenSeeFace](models/licenses/OpenSeeFace-LICENSE.txt)、[MediaPipe](models/licenses/MediaPipe-LICENSE.txt)。来源与测试图片归属见[模型说明](models/models.md)。opentrack 和相机驱动需另行安装，不随包分发。
