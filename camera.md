# FoxSight · 狐瞳 — PS3 Eye 摄像头适配说明

本文档说明 FoxSight · 狐瞳 在 Windows 上适配 Sony PS3 Eye（USB VID:PID `1415:2000`）摄像头并获取 640×480 @ 60 fps 灰度帧的方案。`camera.py` 提供最小采集接口，不负责人脸检测、关键点推理、姿态解算或录像；关键点模型见 [models/models.md](models/models.md)。

## 1. 方案与原理

### 1.1 设备与驱动基线

PS3 Eye 是复合 USB 设备，目标环境中的接口分布如下：

- `USB\VID_1415&PID_2000&MI_00`：`PS3Eye Camera`，设备类 `Image`，服务 `WinUSB`，是视频接口。
- `USB\VID_1415&PID_2000&MI_01`：`USB Camera-B4.09.24.1`，服务 `usbaudio`，是复合设备中的音频接口，不是视频接口。
- USB 设备描述符为 vendor-specific class 0，不是 UVC 摄像头；普通 OpenCV `VideoCapture`、DirectShow 或 Media Foundation 的通用摄像头枚举不能直接使用该视频接口。

适配基线为 Code Laboratories 的 CL-Eye Driver 5.3.0.341（2012-12-06）。其 `PS3EyeCamera.inf` 将接口 0 绑定到 WinUSB，并注册自定义设备接口 GUID `{4cff9941-d72f-4951-9291-03d8fc97fe30}`。

系统目录中的 `CLEyeDevices.dll` 是 32 位 PE 资源 DLL，没有导出表，也没有导入表；它仅被驱动 INF 用作设备图标资源（`DeviceIcon,,,,"%SYSTEMROOT%\System32\CLEyeDevices.dll,-100"`），不是可调用的摄像头 SDK。驱动安装目录通常只包含 `CL-EyeTest.exe`、`PS3EyeAxFilter.ax` 等测试或滤镜组件，没有 `CLEyeMulticam.dll` 运行库，因此 `camera.py` 不采用 CLEye SDK 方案。

### 1.2 采集链路

本模块采用 opentrack 随附的 `modules/ps3eye-subprocess.exe`（同目录需要 `libusb-1.0.dll`）。该 helper 使用 opentrack 的 PS3EYEDriver，按 VID/PID `1415:2000` 过滤设备，通过 libusb 的 WinUSB 后端访问摄像头，支持 640×480、60 fps、Gray 输出。

`camera.py` 不直接操作 USB 控制传输，只启动 helper，并通过固定布局的命名共享内存 `ps3eye-driver-shm` 与 helper 交换设置和帧数据；不会打开其他摄像头，也不会修改驱动或全局设置。共享内存布局以 opentrack 2026.1.0 的 `video-ps3eye/shm-layout.hpp` 为兼容基线。

## 2. 安装与依赖

### 2.1 运行环境

- 操作系统：Windows 64 位。`camera.py` 在非 Windows 平台导入时直接抛出 `RuntimeError`。
- 参考环境：Windows 11 x64、Python 3.11.9 x64、numpy 1.26.4、opentrack 2026.1.0、CL-Eye Driver 5.3.0.341。版本号仅供兼容性参考。
- Python 依赖：仅 `numpy`。`camera.py` 不导入、也不依赖 `cv2`；项目其他模块可能需要 OpenCV，完整依赖见根目录 `requirements.txt`。

### 2.2 外部组件与安装

1. 安装 Code Laboratories 的 CL-Eye Driver，使 PS3 Eye 的视频接口绑定 WinUSB。可在设备管理器或 PnP 中确认 `VID_1415&PID_2000&MI_00` 为 `PS3Eye Camera`、服务为 `WinUSB`、Problem 为 `0`。
2. 安装 opentrack，并确认其 `modules` 目录同时包含 `ps3eye-subprocess.exe` 与 `libusb-1.0.dll`。默认路径为 `%ProgramFiles(x86)%\opentrack\modules\ps3eye-subprocess.exe`；其他安装位置可通过下述方式指定。
3. 运行本模块时，不要让 opentrack 的 PS3 Eye 输入或其他采集程序同时占用该 helper/共享内存，否则会被单实例保护拒绝。

helper 路径的解析顺序为：

1. `Camera(helper_path=...)` 显式传入的路径；
2. 环境变量 `FACE_TRACKER_PS3EYE_HELPER`；
3. 默认路径 `%ProgramFiles(x86)%\opentrack\modules\ps3eye-subprocess.exe`。

helper 同目录缺少 `libusb-1.0.dll` 时，构造 `Camera` 会抛出 `FileNotFoundError`。模块不复制、也不随包分发 opentrack 或驱动文件。

### 2.3 文件

- `camera.py`：单文件实现，无额外复制的 DLL。
- 外部 helper 与 `libusb-1.0.dll` 属于 opentrack 安装；CL-Eye Driver 属于驱动安装。两者均不随本模块分发（见第 7 节）。

## 3. Python 接口

```python
from camera import Camera, CameraError, CameraTimeoutError

cam = Camera()                      # 启动 helper，打开 PS3 Eye，等到首帧才返回
try:
    frame = cam.read(timeout=2.0)   # 阻塞读取一帧；超时抛 CameraTimeoutError
    print(frame.shape, frame.dtype) # (480, 640) uint8，灰度、可写、C 连续

    info = cam.info                 # 可 JSON 序列化的 dict
    print(info["status"])

    lock_result = cam.lock()        # 预热后锁定曝光/增益，返回可 JSON 序列化的 dict
    print(lock_result["status"])
finally:
    cam.close()                     # 退出 helper、解除映射、释放互斥量
```

构造参数（均为关键字参数）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `timeout` | `5.0` | `read()` 默认等待上限（秒）；`0` 表示只检查当前是否已有新帧 |
| `startup_timeout` | `10.0` | 等待 helper 输出首帧的上限（秒） |
| `gain` | `20` | `lock()` 使用的手动增益预设（`0..63`） |
| `exposure` | `255` | `lock()` 使用的手动曝光预设（`0..255`） |
| `warmup_seconds` | `1.5` | `lock()` 预热时长（秒） |
| `warmup_frames` | `12` | `lock()` 预热最少读取帧数 |
| `helper_path` | `None` | 自定义 helper 路径；默认取环境变量或 opentrack 默认路径 |

接口约定：

- `Camera()`：启动 opentrack PS3 Eye helper，打开 640×480 @ 60 fps 灰度流，等到共享内存 `timecode != 0` 才返回。失败抛出 `CameraError`、`CameraTimeoutError` 或文件/系统异常。
- `Camera.read(timeout=None)`：阻塞等待一帧新画面，返回 `numpy.ndarray`，`shape=(480, 640)`、`dtype=np.uint8`、灰度、可写、C 连续。超时抛 `CameraTimeoutError`；helper 退出或状态异常抛 `CameraError`；关闭后调用抛 `CameraError`。
- `Camera.lock(warmup_seconds=None, gain=None, exposure=None)`：先在自动增益/曝光模式下预热（默认至少 1.5 秒且至少 12 帧），再关闭自动增益/曝光并按手动预设锁定，返回可 JSON 序列化的 dict，其中 `status` 为面向用户的中文说明。再次调用会先恢复自动模式预热，再按该次调用参数重新锁定。
- `Camera.info`：属性，返回可 JSON 序列化的状态字典，每次访问生成新字典。主要字段包括 `backend`、`device`、`width`/`height`/`fps`/`format`/`dtype`/`channels`/`frame_bytes`、`helper`（`path`/`pid`/`running`）、`shared_memory`（`name`/`map_size`）、`state`、`open`、`timeout`、`controls`、`status`、`last_error`。
- `Camera.close()`：幂等。通过共享内存请求 helper 退出，必要时 `terminate`/`kill`，随后解除共享内存映射并关闭句柄。支持 `with Camera() as cam:` 上下文管理。

## 4. `lock()` 的锁定范围与限制

`lock()` 返回结构示例（数值和说明文本仅作示例）：

```json
{
  "status": "已预热 90 帧（1.50 秒），并锁定曝光=255、增益=20（手动预设，并非自动值回读）；白平衡未锁定：……",
  "locked": {"exposure": true, "gain": true, "white_balance": false},
  "auto_gain": false,
  "warmup": {"frames": 90, "seconds": 1.5, "mean_luma": 0.0},
  "exposure": {"value": 255, "locked": true, "source": "manual_preset", "note": "……"},
  "gain": {"value": 20, "locked": true, "source": "manual_preset", "note": "……"},
  "white_balance": {"locked": false, "mode": "auto", "reason": "……"},
  "mean_luma": 0.0,
  "elapsed_seconds": 0.0
}
```

限制必须明确：

1. **曝光/增益是手动预设，不是自动值回读**：helper 只接受 `gain`、`exposure`、`auto_gain` 写入，不提供自动曝光/自动增益结果回读接口。默认使用 PS3EYEDriver 的默认预设 `exposure=255`、`gain=20`；也可以通过 `Camera(exposure=..., gain=...)` 或 `lock(exposure=..., gain=...)` 指定。返回字典和 `Camera.info` 都以 `source: "manual_preset"` 明确标记，`status` 也写明“并非自动值回读”。
2. **白平衡无法锁定**：opentrack helper 的共享内存输入结构只有 `gain`、`exposure`、`auto_gain`、`test_pattern`，没有 AWB/白平衡字段；helper 内 PS3EYEDriver 的 `awb_` 默认为 `true` 且在启动时固定开启自动白平衡。因此 `lock()` 只锁定曝光与增益，`white_balance.locked` 固定为 `false`，不会伪称已锁定。灰度输出下白平衡影响相对有限，但不能视为已锁白平衡。
3. **状态切换**：第一次 `lock()` 前摄像头处于自动增益/曝光模式；`lock()` 后 `info["controls"]["auto_gain"]` 为 `false`。再次调用 `lock()` 会先恢复自动模式预热，再按该次调用参数重新锁定。
4. **单实例保护**：同一会话只允许一个 `Camera` 实例，也不会接管已存在的 `ps3eye-driver-shm`。只要其他 `Camera` 实例、opentrack 或其他采集进程占用了该共享内存，就抛出 `CameraError` 拒绝接管，不覆盖对方内容。细节见 5.4。

## 5. 内部实现与兼容性

### 5.1 共享内存布局

共享内存布局对应 opentrack `video-ps3eye/shm-layout.hpp`，与 opentrack 2026.1.0 的 `ps3eye-subprocess.exe` 保持兼容：

| 项目 | 值 |
| --- | --- |
| 映射大小 | `922048` 字节（`0xE11C0`） |
| 灰度 VGA 帧数据偏移 | `265` |
| 灰度 VGA 帧大小 | `307200` 字节（`0x4B000`） |
| `shm_out` 字段偏移 | `timecode` `+0`（uint32）、`settings_updated_ack` `+4`（uint32）、`status` `+8`（uint8）、`error_string` `+9`（256 字节） |
| `shm_in` 起始偏移 | `921984`（`0xE1180`，128 字节对齐） |
| `shm_in` 字段偏移 | `settings_updated` `+0`（uint32）、`framerate` `+4`、`channels` `+5`、`resolution` `+6`、`gain` `+7`、`exposure` `+8`、`auto_gain` `+9`、`test_pattern` `+10`、`do_exit` `+11` |

- 帧格式固定为 VGA（`resolution=1`；`0` 为 QVGA）、`channels=1`、`framerate=60` 的灰度帧。
- helper 按 VID/PID `0x1415:0x2000` 枚举设备，而不是打开任意摄像头。

### 5.2 进程与帧同步

- 启动 helper 时将 `stdin`/`stdout`/`stderr` 重定向到 `DEVNULL`，并设置 `CREATE_NO_WINDOW`，避免控制台窗口和管道阻塞。
- `read()` 用共享内存的 `timecode` 判断新帧；拷贝 307200 字节前后各读一次 `timecode`，不一致就重试，尽量避免读取撕裂帧。
- 共享内存设置更新采用“先写字段、最后写 `settings_updated` cookie”的顺序；helper 会把 `settings_updated_ack` 写回相同 cookie 后才认为生效。

### 5.3 首帧与超时

- `Camera()` 初始化共享内存后启动 helper，并轮询 `timecode != 0`；超过 `startup_timeout` 抛 `CameraTimeoutError`。
- `read()` 在等待新帧时检查 helper 存活状态；helper 提前退出会读取共享内存中的错误文本并抛出 `CameraError`。
- 设置更新等待 ack 的超时时间为 5 秒；超时抛 `CameraTimeoutError`。

### 5.4 单实例与资源占用

- 使用会话级互斥量 `Local\face-tracker-ps3eye-shm-owner-v1` 保证同一会话只有一个本模块实例。
- 创建共享内存前用 `OpenFileMappingW` 检查 `ps3eye-driver-shm` 是否已存在；若已存在（例如 opentrack 或其他采集进程正在使用），则抛出 `CameraError` 拒绝接管，不覆盖对方内容。
- `close()` 会按顺序请求 helper 退出、等待、必要时终止进程，并解除共享内存映射、关闭互斥量和文件映射句柄。

### 5.5 版本兼容性

上述偏移和大小对应 opentrack 2026.1.0 的 helper。升级 opentrack 后，若 helper 的共享内存布局发生变化，`camera.py` 中的常量需要同步更新，否则会出现读不到帧、参数不生效或首帧超时。模块级测试可在不打开摄像头的条件下覆盖共享内存布局和状态机，但真实 640×480 @ 60 fps 出流、曝光/增益预设成像、自动白平衡行为和长期稳定性仍取决于 helper、驱动与 USB 供电，应在目标机器上实拍确认。

## 6. 故障排查

| 现象/错误 | 原因与处理 |
| --- | --- |
| `找不到 opentrack PS3 Eye helper` 或缺少 `libusb-1.0.dll` | 确认 opentrack 安装完整，`modules` 目录存在 helper 与 `libusb-1.0.dll`；或设置 `FACE_TRACKER_PS3EYE_HELPER` / 传入 `helper_path`。 |
| `另一个 Camera 实例...` 或 `共享内存 ... 已存在` | 同一会话已有 `Camera`、opentrack 的 PS3 Eye 输入或其他采集程序占用 `ps3eye-driver-shm`。关闭占用程序后重试；若上次进程被强杀留下孤儿 `ps3eye-subprocess.exe`，结束该 helper 后重试。 |
| `PS3 Eye helper 已退出 ... no camera found` | 检查 USB 设备是否为 `1415:2000`、视频接口驱动服务是否为 `WinUSB`、是否被其他程序占用。 |
| `等待 PS3 Eye 启动并输出首帧超时` | 可增大 `Camera(startup_timeout=...)`；确认 helper 能单独正常打开 PS3 Eye，并检查 USB 连接和供电。 |
| `读取 PS3 Eye 帧超时` | 可增大 `Camera(timeout=...)` 或 `read(timeout=...)`；如果 helper 仍存活但相机停止出帧，检查 USB 连接和供电。 |
| 在非 Windows 平台导入 `camera` | 本模块仅支持 Windows。 |

## 7. 许可与再分发

- 项目代码许可：FoxSight · 狐瞳 本体代码采用 MIT License，见仓库根目录 `LICENSE`（Copyright (c) 2026 FoxSight contributors）。
- 本模块不随包分发第三方二进制：opentrack 的 `ps3eye-subprocess.exe`、`libusb-1.0.dll` 以及 Code Laboratories 的 CL-Eye 驱动均由用户自行安装。公开再分发或制作安装包时，请勿直接打包这些第三方文件，除非已核对并遵守其各自许可；建议在安装说明中要求用户单独安装 opentrack 和驱动。
- `camera.py` 只从共享内存读取帧到调用方内存，不落盘、不上传、不保存用户影像；录像和数据处理由上层模块负责。公开发布时应避免附带用户录制文件或个人影像。
- 本文档提及的设备名称、驱动名称和第三方项目名称仅用于说明兼容性，不表示其权利人对 FoxSight · 狐瞳 的背书。
