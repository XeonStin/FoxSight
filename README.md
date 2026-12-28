# FoxSight · 狐瞳

**用一台 PS3 Eye 转头看六点、低头看仪表。** FoxSight 是面向 DCS World 等飞行模拟器的无标记头部跟踪器。不需要帽夹、反光贴或红外灯。它在本机 CPU 上估计头部朝向，通过 UDP 把偏航和俯仰交给 [opentrack](https://github.com/opentrack/opentrack) 映射到游戏。

**Windows 11 x64 · PS3 Eye · 2DoF · 默认 One Euro**　|　[飞行速查](Flight.txt) · [相机后端](camera.md) · [模型与许可](models/models.md)

只跟踪头部，不跟踪眼球。飞行模式不输出滚转或平移，不能用身体前倾来放大仪表。目前只支持 PS3 Eye，不支持笔记本内置摄像头或普通 UVC 摄像头。

## 第一次安装

1. **检查相机。** 使用 Sony PlayStation Eye（PS3 Eye），视频接口需使用 WinUSB。把镜头居中固定在显示器下方，略微仰起，离脸约 50–80 cm，避免强逆光和眼镜反光。不要修改麦克风接口。驱动和兼容性见 [camera.md](camera.md)。
2. **安装 [opentrack](https://github.com/opentrack/opentrack/releases)。** 已验证 2026.1.0。安装目录的 `modules` 下应有 `ps3eye-subprocess.exe` 和 `libusb-1.0.dll`。FoxSight 会单独调用这个相机助手，不需要在 opentrack 里再开摄像头。
3. **安装 [Python 3.11 x64](https://www.python.org/downloads/release/python-3119/)。** 使用 Windows 64 位安装器，保留 `pip`、`py` 启动器和 Tcl/Tk。
4. **下载并解压。** 在 GitHub 选择 **Code → Download ZIP**，完整解压到可写目录，例如 `C:\FoxSight`。不要在压缩包里直接运行。源码附带模型及其许可，无需另外寻找模型。
5. **双击 `Setup.cmd`。** 脚本在项目内创建 `.venv`、校验资源、联网安装 [Python 依赖](requirements.txt) 并检查运行环境。看到 `FoxSight is ready` 即可关闭。它不会安装驱动、打开摄像头或覆盖 opentrack 配置。

## 第一次进入座舱

1. 在 opentrack 的配置菜单打开配置目录（通常为“文档\opentrack-2.3”），把 [DCS-FoxSight.ini](DCS-FoxSight.ini) **复制**进去。如果已有同名自定义配置，不要覆盖。列表未刷新时重开 opentrack。
2. 选中 `DCS-FoxSight.ini`，核对下表，点击 opentrack 的 **Start**。也可按表手动新建配置。
3. 双击 **`Flight.cmd`**，点击 **开启摄像头**。预热完成后，以平时的坐姿正视屏幕，按 **Ctrl+Alt+F8**，保持静止约两秒。每次开启都要校准；显示“跟踪中”才会发送数据。
4. 在 opentrack 查看 **Raw tracker data** 和 **Game data**。头向右转时偏航为正，低头时俯仰为正。若方向相反，先停止 FoxSight，再切换相应轴的反向开关，勿在两边同时反转。
5. 保持跟踪，进入 DCS 座舱，在地面确认视角。**最小化 FoxSight** 可停止绘制预览，跟踪和输出继续运行。日常飞行不需要开实验室。

| opentrack 设置 | 推荐值 |
| --- | --- |
| Input | UDP over network，端口 `4242`，附加旋转为 0 |
| Output | freetrack 2.0 Enhanced |
| Filter | None 或留空，避免再次滤波 |
| 轴来源 | Yaw → Yaw、Pitch → Pitch；Roll、X、Y、Z 禁用 |
| 自动居中 | 关闭启动时居中，使用 FoxSight 回中 |

示例映射将 15° 真实偏航放大到约 39°，45° 放大到 180°；15° 俯仰对应约 36°，30° 对应 90°。这是**曲线设定**，不是跟踪范围保证。看仪表时过于灵敏就降低 Mapping 曲线靠近中心部分的斜率；转头看不到身后则调整外段。已有可用的 UDP 配置可以继续使用。

## 飞行控制

| 操作 | 效果 |
| --- | --- |
| `Ctrl+Alt+F8` | 首次校准约 2 秒，之后回中约 0.45 秒。重校失败保留旧零位。 |
| `Ctrl+Alt+F9` | 暂停 / 恢复。暂停时保持视角，仍然读取相机；回中前先恢复。 |
| 滤波下拉框 | 飞行中可切换七档。首次使用默认 **One Euro · 平衡**，已有设置优先。 |
| 停止并释放相机 | 结束跟踪，正常停止时向 opentrack 发送归零包。 |

短暂失跟时先保持约 0.30 秒，之后用约 0.65 秒回中，重新捕获时平滑过渡。快捷键冲突时可用窗口按钮。校准只设定正前方，**不会自动改变滤波参数**。

## 常见问题

- **双击没有窗口**：确认完整解压并成功运行 `Setup.cmd`。在项目目录的 PowerShell 运行 `.\.venv\Scripts\python.exe -X utf8 cockpit.py` 查看错误。不要在同一环境混装多个 ONNX Runtime 变体。
- **找不到相机助手**：非标准安装可在 PowerShell 中设置 `$env:FACE_TRACKER_PS3EYE_HELPER = 'C:\实际安装目录\modules\ps3eye-subprocess.exe'`，再从同一窗口运行 `.\Flight.cmd`。保留助手与 DLL 的原有目录结构。
- **相机被占用**：停止实验室预览或其他摄像头程序。opentrack 输入选 UDP，不能同时选 neuralnet 或 PS3 Eye。
- **校准失败或频繁丢脸**：改善正面照明，让眼角、嘴角和下巴入镜。确认预热后画面不过暗，静止两秒重试。预热后使用固定曝光和增益预设，不会按房间自动优化。
- **显示已发，但 opentrack 不动**：UDP 没有接收确认。检查两端端口一致、接收端已 Start。FoxSight 只发送到 `127.0.0.1`；接收端可能监听其他网卡，无需公网开放或路由器端口转发。
- **opentrack 有数据但 DCS 不动**：先检查 Game data 和输出协议，再保持跟踪重启游戏。若程序意外退出导致视角停在原处，先停止 opentrack。
- **微调反应偏慢**：One Euro 着重压低低速抖动，极小动作可能被削弱。可对比“双低通门控 · 飞行”。快速横转同时轻微点头也可能触发俯仰保护。

## 性能与信号处理

YuNet 低频定位人脸，OpenSeeFace 在 CPU 上周期性更新关键点。帧间用局部双向 LK 光流跟踪，选取 9 个点求解 PnP，再相对中立头位提取角度。相机内参和脸模为近似值，身体平移、遮挡或大角度侧脸仍可能造成误差。

七档共用偏航与俯仰联合启停、光流方向辅助、快速横转俯仰保护和急停保持。正常跟踪时限制合成角速度，提速时限制加速度和加加速度；停止和反向优先，不强制滑行。限制作用于 opentrack 映射前的角度。改进版 One Euro 在约 60 FPS 的低速运动中用三帧均值削弱周期性纹波，快速转动时提高响应。

**窗口约 60 FPS，UDP 目标 120 Hz。** 发送线程回看 23 ms，在相邻姿态之间线性插值，不额外推理，没有新样本时保持最新值。每包 48 字节，六个小端 `float64`：`0, 0, 0, Yaw, Pitch, 0`，角度单位为度。

在 Ryzen 9 7940HX 上用约一分钟的 640×480 录像按原时间戳回放，One Euro 飞行链路实测约 60.02 FPS、120 Hz 本机 UDP，测试进程约占 0.18 个逻辑核、常驻内存约 100 MiB。该数字包含解码和回环接收，不含摄像头助手、预览、opentrack 和 DCS。**23 ms 是插值缓冲，不是摄像头到游戏画面的总延迟**。实际表现取决于负载、光线和设备。

## 可选：录像实验室与测试

双击 `Start.cmd` 打开实验室。点击 **开启预览 → 校准 → 开始录制**，跟随提示完成约 60 秒动作。可按时间戳回放，或选 **分析四组配置** 比较 OpenSeeFace / MediaPipe 与 CPU / DirectML。建议退出游戏后再跑离线分析。实验室保留三轴旋转用于研究，不会改变飞行输出。

在项目目录用 PowerShell 运行以下检查，不会打开摄像头：

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_tracker test_flight
.\.venv\Scripts\python.exe models\scripts\download_models.py --check
.\.venv\Scripts\python.exe smoke.py models\testdata\astronaut.png
```

最后一项使用公开测试图片检查四种模型/后端组合，需要可用的 DirectML 设备。飞行模式不要求使用独立显卡。

### 比较自己的录像

以下示例里的 `录制目录` 和 `analysis-示例` 请换成实验室实际生成的文件夹名。使用新的结果目录，避免覆盖旧报告。

```powershell
$python = '.\.venv\Scripts\python.exe'
$session = '.\sessions\录制目录'
& $python filter_compare.py --source "$session\analysis-示例\osf-cpu\angles.csv" --out "$session\filters-01"
& $python stability_compare.py --recording $session --out "$session\flight-01"
```

第一条比较独立滤波器，第二条从 `raw.avi` 和 `frames.csv` 重算完整飞行控制器，不需要先跑第一条。评估自定义动作时，用 `--help` 查看静止、运动和急停区间的参数。不要把没有回正的片尾当作静止样本。相对原始姿态的滞后不代表真实角度误差。

## 隐私与许可

- 打开窗口不会自动采集。飞行模式不录制视频、不采集麦克风；端口、轴方向和滤波选择保存在本地 `flight-settings.json`。
- 实验室主动录制后，原片、时间戳和分析结果保存在 `sessions/`。**清理本次原片** 只会在确认后删除 `raw.avi`，不会删除仍包含人脸的 `overlay.avi` 或姿态数据。不要将整个工作目录公开分享。
- FoxSight 原创代码采用 [MIT](LICENSE)。第三方资源保留各自条款：[YuNet](detector/license/LICENSE)、[OpenSeeFace](models/licenses/OpenSeeFace-LICENSE.txt)、[MediaPipe](models/licenses/MediaPipe-LICENSE.txt)。来源与测试图片归属见[模型说明](models/models.md)。opentrack 和相机驱动需另行安装。
