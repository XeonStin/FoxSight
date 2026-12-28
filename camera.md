# FoxSight · 狐瞳 — 摄像头适配说明

本文档说明 FoxSight · 狐瞳 在 Windows 上的相机适配、采集格式与限制。当前支持两条路径：

- **通用 Windows 相机**：Windows 能正常提供视频流的常见笔记本内置相机和 USB 相机，按名称选择，使用 DirectShow（优先）或 Media Foundation 采集。
- **Sony PS3 Eye**（USB VID:PID `1415:2000`）：视频接口需绑定 WinUSB，通过 opentrack 的 `ps3eye-subprocess.exe` 助手和共享内存取流。

两条路径都向跟踪和录像模块提供 640×480、`uint8` 灰度帧。`cameras.py` 负责设备枚举、打开和通用相机的低延迟采集，`camera_picker.py` 提供飞行与实验室共用的相机下拉/刷新控件，`camera.py` 提供 PS3 Eye 专用采集接口；相机模块不负责人脸检测、关键点推理、姿态解算或录像。关键点模型见 [models/models.md](models/models.md)。

## 1. 支持范围与采集方案

### 1.1 通用 Windows 相机（内置 / USB）

- **支持对象**：面向 Windows 能正常提供视频流的常见内置相机和 USB 相机（普通 UVC 等）。**不能保证所有设备**：专有协议相机、虚拟相机、网络流或特殊多路设备可能无法枚举、打开或出流，实际取决于设备、驱动和 Windows 视频后端。
- **枚举与选择**：`cameras.devices()` 按名称列出设备，**枚举过程不打开视频流**；只打开用户选中的设备一次，不会逐个试开。设备 ID 由后端、设备路径或名称的哈希生成，不保存 USB 序列号。若所选设备已断开或无法唯一识别，`open_camera()` 抛出错误，要求刷新并重新选择，**不会擅自切换**到其他设备。
- **后端**：列出并支持 DirectShow 与 Media Foundation（`BACKENDS` 顺序为 DirectShow、Media Foundation），默认优先 DirectShow；每种设备条目带有对应后端标签，可手动选择另一种后端。后端索引只对当次枚举有效，不应缓存；界面通过设备 ID 记住选择，刷新后若同一设备仍在列表中会继续匹配。
- **采集偏好**：`Webcam` 用 `cv.VideoCapture(index, backend)` 打开设备，并以 `CAP_PROP_FRAME_WIDTH/HEIGHT/FPS` 请求 640×480、60 FPS。这些只是请求值，驱动协商出的分辨率与帧率可以不同；实现保留驱动协商的格式和曝光设置。
- **画面处理**：`gray_frame()` 先在原始画面中取面积最大的 4:3 居中区域（必要时左右或上下裁切），再用 BGR→GRAY 转为灰度，最后缩放到 640×480。宽屏画面不会被拉伸，也不会引入额外推理。
- **帧率与低帧率**：目标是 60 FPS，驱动只能提供更低帧率时自动回退到实际帧率；`Webcam.info` 用最近最多 45 帧的实收时间计算平均 `fps`，飞行程序每秒依据处理帧率更新插值延时目标，并给出 `source_width`、`source_height` 和请求值 `requested_fps=60`。低帧率下，飞行控制会相应延长快速回中的采样窗口（有界），UDP 插值的回看延时会按实际帧间隔延长（有界，详见 `flight.py` 的 `PoseBuffer.set_rate`），因此响应与回中会变慢。
- **自动曝光**：普通相机的曝光、增益和白平衡沿用 Windows 驱动的自动控制，FoxSight 不写入曝光/增益，也不套用 PS3 Eye 的寄存器预设。`Webcam.lock()` 只做预热并返回当前状态，不锁定驱动曝光。
- **错误与释放**：打开失败、空画面、不支持的像素格式、无画面或断开分别给出中文错误；`read()` 超时抛 `CameraTimeoutError`。`Webcam` 使用单一采集线程与可覆盖的一帧槽位，不排队积压；`close()` 通知线程退出并等待释放（DirectShow 在采集线程内释放设备）。

### 1.2 PS3 Eye 设备与驱动基线

PS3 Eye 是复合 USB 设备，目标环境中的接口分布如下：

- `USB\VID_1415&PID_2000&MI_00`：`PS3Eye Camera`，设备类 `Image`，服务 `WinUSB`，是视频接口。
- `USB\VID_1415&PID_2000&MI_01`：`USB Camera-B4.09.24.1`，服务 `usbaudio`，是复合设备中的音频接口，不是视频接口。
- USB 设备描述符为 vendor-specific class 0，不是 UVC 摄像头；普通 OpenCV `VideoCapture`、DirectShow 或 Media Foundation 的通用摄像头枚举不能直接使用该视频接口。

适配基线为 Code Laboratories 的 CL-Eye Driver 5.3.0.341（2012-12-06）。其 `PS3EyeCamera.inf` 将接口 0 绑定到 WinUSB，并注册自定义设备接口 GUID `{4cff9941-d72f-4951-9291-03d8fc97fe30}`。

系统目录中的 `CLEyeDevices.dll` 是 32 位 PE 资源 DLL，没有导出表，也没有导入表；它仅被驱动 INF 用作设备图标资源（`DeviceIcon,,,,"%SYSTEMROOT%\System32\CLEyeDevices.dll,-100"`），不是可调用的摄像头 SDK。驱动安装目录通常只包含 `CL-EyeTest.exe`、`PS3EyeAxFilter.ax` 等测试或滤镜组件，没有 `CLEyeMulticam.dll` 运行库，因此 `camera.py` 不采用 CLEye SDK 方案。

### 1.3 PS3 Eye 采集链路

本模块采用 opentrack 随附的 `modules/ps3eye-subprocess.exe`（同目录需要 `libusb-1.0.dll`）。该 helper 使用 opentrack 的 PS3EYEDriver，按 VID/PID `1415:2000` 过滤设备，通过 libusb 的 WinUSB 后端访问摄像头，支持 640×480、60 fps、Gray 输出。

`camera.py` 不直接操作 USB 控制传输，只启动 helper，并通过固定布局的命名共享内存 `ps3eye-driver-shm` 与 helper 交换设置和帧数据；不会打开其他摄像头，也不会修改驱动或全局设置。共享内存布局以 opentrack 2026.1.0 的 `video-ps3eye/shm-layout.hpp` 为兼容基线。**普通内置或 USB 相机不需要该 helper。**

## 2. 安装与运行环境

### 2.1 便携版与源码

- **便携版**：从 [GitHub Releases](https://github.com/XeonStin/FoxSight/releases/latest) 下载 `FoxSight-v0.2.0-Windows-x64.zip`，完整解压后双击 `FoxSight.exe`。Windows x64 只打包飞行版（不含实验室），已附带 CPU 推理运行库、模型和必要组件，不需要 Python、`Setup.cmd` 或下载模型。设置保存在 `%LOCALAPPDATA%\FoxSight\flight-settings.json`。
- **源码**：Windows 64 位、Python 3.11.9 x64；参考环境为 Python 3.11.9 x64、numpy 1.26.4、opencv-python 4.11.0.86、cv2-enumerate-cameras 1.4.0、onnxruntime-directml 1.22.0、pillow 11.3.0、psutil 7.0.0。版本号仅供兼容性参考。源码设置沿用项目根目录 `flight-settings.json`，兼容旧配置；首次使用且没有设置文件时优先选择第一个普通相机，旧配置缺少 `camera_id` 时仍选择 PS3 Eye。实验室（`Start.cmd`）只随源码提供。
- 完整依赖见根目录 `requirements.txt`。`cameras.py` 依赖 `cv2`、`numpy` 和 `cv2-enumerate-cameras`；`camera.py`（PS3 Eye 专用）只依赖 `numpy`，不导入 `cv2`。`camera.py` 在非 Windows 平台导入时直接抛出 `RuntimeError`。

### 2.2 外部组件与安装

1. **通用相机**：使用 Windows 中已安装的相机驱动（常见设备使用系统自带驱动）即可，无需 opentrack helper；首次使用时需在 Windows 隐私设置中允许桌面应用访问相机。
2. **PS3 Eye**：安装 Code Laboratories 的 CL-Eye Driver，使 PS3 Eye 的视频接口绑定 WinUSB。可在设备管理器或 PnP 中确认 `VID_1415&PID_2000&MI_00` 为 `PS3Eye Camera`、服务为 `WinUSB`、Problem 为 `0`。再安装 opentrack，并确认其 `modules` 目录同时包含 `ps3eye-subprocess.exe` 与 `libusb-1.0.dll`。
3. 运行 PS3 Eye 采集时，不要让 opentrack 的 PS3 Eye 输入或其他采集程序同时占用该 helper/共享内存，否则会被单实例保护拒绝。

PS3 Eye helper 路径的解析顺序为：

1. `Camera(helper_path=...)` 显式传入的路径；
2. 环境变量 `FACE_TRACKER_PS3EYE_HELPER`；
3. 默认路径 `%ProgramFiles(x86)%\opentrack\modules\ps3eye-subprocess.exe`。

helper 同目录缺少 `libusb-1.0.dll` 时，构造 `Camera` 会抛出 `FileNotFoundError`。模块不复制、也不随包分发 opentrack 或驱动文件。

### 2.3 文件

- `cameras.py`：设备枚举、打开、通用相机 `Webcam` 与 `gray_frame()`，复用 `camera.py` 的 `CameraError` / `CameraTimeoutError`。
- `camera_picker.py`：飞行和实验室共用的 `CameraPicker`（下拉框、刷新、未连接提示、采集中禁用）；刷新只调用 `cameras.devices()`，不打开相机。
- `camera.py`：PS3 Eye 单文件实现，无额外复制的 DLL。
- 外部 helper 与 `libusb-1.0.dll` 属于 opentrack 安装；CL-Eye Driver 属于驱动安装。两者均不随本模块分发（见第 8 节）。

## 3. Python 接口

### 3.1 设备选择与通用相机

```python
from cameras import Device, devices, gray_frame, open_camera

for item in devices():          # 只枚举，不打开视频流；包含 PS3 Eye 专用条目
    print(item.id, item.label)

camera_id = input('输入要打开的设备 ID：').strip()
cam = open_camera(camera_id)    # 只打开选中的设备；PS3 Eye 返回 camera.Camera
try:
    frame = cam.read(timeout=2.0)   # (480, 640) uint8 灰度、可写、C 连续
    print(cam.info)                 # 通用相机含 name/source_width/source_height/fps 等
    print(cam.lock())               # 预热并返回状态；不锁定曝光
finally:
    cam.close()
```

- `cameras.devices()`：返回 `Device` 列表。每个 `Device` 有 `id`、`label`、`index`、`backend`；标签形如 `<名称> · DirectShow #N`、`<名称> · Media Foundation #N`，末尾另含 `PS3 Eye · WinUSB / opentrack`（`PS3.id == 'ps3eye'`）。
- `camera_picker.CameraPicker`：界面层下拉框与 **刷新** 按钮。刷新只重新枚举、不打开相机；保留当前选择；已保存但当前未枚举到的设备显示为“（未连接）”而不会自动切换；采集期间禁用选择和刷新。`default_camera_id()` 在无设置时选择第一个普通相机，否则回退 PS3 Eye。
- `cameras.open_camera(camera_id='ps3eye')`：`'ps3eye'` 返回 `camera.Camera`；其他 ID 必须能在当前枚举中唯一匹配，否则抛 `CameraError` 并提示刷新、重新选择。
- `Webcam.read(timeout=2.0)`：阻塞取最新一帧，返回 640×480、`uint8` 灰度图；超时抛 `CameraTimeoutError`，设备断开/无画面/已关闭抛 `CameraError`。读取后 `cam.frame_time` 是该帧的 `perf_counter` 时间戳。
- `Webcam.lock(warmup_seconds=.6)`：预热并返回可 JSON 序列化的状态字典（包含实际源分辨率、实测 FPS 和“驱动曝光”）；不设置、也不锁定曝光或增益。
- `Webcam.info`：属性，返回 `name`、`source_width`、`source_height`、`fps`（近期平均帧率）、`width=640`、`height=480`、`requested_fps=60`。
- `Webcam.close()`：幂等，停止采集线程并释放 `cv.VideoCapture`；支持 `with open_camera(...) as cam:`。
- `cameras.gray_frame(image)`：把任意常见宽高比画面等比居中裁切并缩放为 640×480 灰度；空画面、非 `uint8` 或不支持的通道数抛 `CameraError`。

### 3.2 PS3 Eye 专用 `Camera`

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

## 4. 曝光、白平衡与 `lock()` 的边界

### 4.1 通用相机：沿用驱动

- 通用相机的曝光、增益和白平衡完全由 Windows 相机驱动控制，FoxSight 不修改这些控制，也不把 PS3 Eye 的手动预设（`exposure=255`、`gain=20`）写入普通相机。
- `Webcam.lock()` 只读取并丢弃预热帧（默认 0.6 秒），随后返回实际源分辨率、实测 FPS 和“驱动曝光”状态；它不会关闭自动曝光，也不会声称已锁定曝光/增益/白平衡。
- 若画面过暗、自动曝光来回变化或驱动不支持所需帧率，应改善照明、调整相机应用/驱动设置或换用其他设备；FoxSight 不保证每台相机的自动曝光表现。

### 4.2 PS3 Eye：手动预设与限制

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
4. **单实例保护**：同一会话只允许一个 `Camera` 实例，也不会接管已存在的 `ps3eye-driver-shm`。只要其他 `Camera` 实例、opentrack 或其他采集进程占用了该共享内存，就抛出 `CameraError` 拒绝接管，不覆盖对方内容。细节见 5.5。

## 5. 内部实现与兼容性

### 5.1 通用相机帧处理与背压

- `Webcam` 只有一个采集线程和一个可覆盖的最新帧槽位，不建立 FIFO；`read()` 取走最新一帧，因此不会积压旧帧或把延迟越积越大。帧时间戳在 `cap.read()` 返回后立即用 `perf_counter()` 记录。
- `gray_frame()` 先取最大 4:3 居中区域：`width = min(w, h * 4 // 3)`、`height = min(h, w * 3 // 4)`，再居中裁切。三通道或四通道画面转灰度；尺寸不是 640×480 时，裁切后宽度大于 640（缩小）用 `INTER_AREA`，其余情况用 `INTER_LINEAR`，最后转为 C 连续数组。该处理保持比例，不拉伸人脸。
- `info` 中 FPS 是最近最多 45 帧的实收平均帧率，不是 `CAP_PROP_FPS` 的请求值。飞行窗口每秒更新一次；自动曝光可能导致帧率发生变化，缓冲延时会渐进调整，避免视角倒退。
- 低帧率时，`flight.py` 的 `PoseBuffer.set_rate(fps)` 会在 `0 < fps < 50` 时把插值回看延时按实际帧间隔设为 `min(0.080, 1/fps + 0.007)` 秒（60 FPS 仍为约 23 ms）；快速回中在 0.45 秒窗口结束后若采样帧数仍不足 10 帧，会最多延长到约 1 秒。两者都不会外推越过停止点。以上为当前实现边界，具体行为以实现和测试为准。
- 错误路径：打开失败、`cap.read()` 返回空、格式不支持、断开和超时都会通过 `CameraError` / `CameraTimeoutError` 报告，并在 `finally` 中释放 `VideoCapture`。

### 5.2 共享内存布局（PS3 Eye）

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

### 5.3 进程与帧同步（PS3 Eye）

- 启动 helper 时将 `stdin`/`stdout`/`stderr` 重定向到 `DEVNULL`，并设置 `CREATE_NO_WINDOW`，避免控制台窗口和管道阻塞。
- `read()` 用共享内存的 `timecode` 判断新帧；拷贝 307200 字节前后各读一次 `timecode`，不一致就重试，尽量避免读取撕裂帧。
- 共享内存设置更新采用“先写字段、最后写 `settings_updated` cookie”的顺序；helper 会把 `settings_updated_ack` 写回相同 cookie 后才认为生效。

### 5.4 首帧与超时（PS3 Eye）

- `Camera()` 初始化共享内存后启动 helper，并轮询 `timecode != 0`；超过 `startup_timeout` 抛 `CameraTimeoutError`。
- `read()` 在等待新帧时检查 helper 存活状态；helper 提前退出会读取共享内存中的错误文本并抛出 `CameraError`。
- 设置更新等待 ack 的超时时间为 5 秒；超时抛 `CameraTimeoutError`。

### 5.5 单实例与资源占用（PS3 Eye）

- 使用会话级互斥量 `Local\face-tracker-ps3eye-shm-owner-v1` 保证同一会话只有一个本模块实例。
- 创建共享内存前用 `OpenFileMappingW` 检查 `ps3eye-driver-shm` 是否已存在；若已存在（例如 opentrack 或其他采集进程正在使用），则抛出 `CameraError` 拒绝接管，不覆盖对方内容。
- `close()` 会按顺序请求 helper 退出、等待、必要时终止进程，并解除共享内存映射、关闭互斥量和文件映射句柄。

### 5.6 版本兼容性

上述偏移和大小对应 opentrack 2026.1.0 的 helper。升级 opentrack 后，若 helper 的共享内存布局发生变化，`camera.py` 中的常量需要同步更新，否则会出现读不到帧、参数不生效或首帧超时。通用相机的可用性取决于设备驱动和 Windows 的 DirectShow / Media Foundation 实现，不能保证在所有设备上获得 640×480 或 60 FPS，实际值以 `Webcam.info` 和界面显示为准。

## 6. 验证范围与限制

- 本文档不表示所有通用相机型号都已实机验证。支持范围是 Windows 能正常提供视频流的常见内置和 USB 相机；专有设备、虚拟相机、网络流或特殊驱动可能不可用。
- 既有性能与评测数据（例如 README 中的 60.02 FPS、120 Hz、CPU 占用和内存数据）来自 **PS3 Eye 640×480 @ 60 FPS 的旧录像回放**，只适用于该旧路径，不能外推到通用相机、低帧率或便携包。
- 一台普通 UVC 相机在 DirectShow 短测中返回 640×480 画面，预热后约 15 FPS，结束后正常释放。此项只验证取帧和释放，未测量游戏延迟。设备、驱动和照明都会影响实际帧率；弱光下可先增加正面照明。

## 7. 故障排查

| 现象/错误 | 原因与处理 |
| --- | --- |
| 相机列表为空或没有所插相机 | 确认 Windows 相机隐私权限、USB 连接和驱动；点 **刷新**；分别查看 DirectShow 与 Media Foundation 条目。不能保证所有设备可被枚举。 |
| `无法打开摄像头` / 无画面或已断开 | 关闭其他占用摄像头的程序；换用另一种采集方式；重新插拔后刷新。Windows 权限或设备占用是常见原因。 |
| `等待摄像头画面超时` | 检查设备是否被占用、驱动是否正常或换用另一种采集方式；确认 `read(timeout=...)` 足够长。 |
| 帧率低于 60 | 目标 60 是请求值，驱动可能协商为较低帧率并回退；以界面/`info["fps"]` 为准。低帧率下回中采样和 UDP 插值延时都会相应延长。 |
| 画面看着被裁切 | 为保持比例不拉伸，非 4:3 画面会等比缩放后居中裁切为 640×480 灰度；这是预期行为。 |
| `找不到 opentrack PS3 Eye helper` 或缺少 `libusb-1.0.dll`（仅 PS3 Eye） | 确认 opentrack 安装完整，`modules` 目录存在 helper 与 `libusb-1.0.dll`；或设置 `FACE_TRACKER_PS3EYE_HELPER` / 传入 `helper_path`。普通相机不需要 helper。 |
| `另一个 Camera 实例...` 或 `共享内存 ... 已存在`（仅 PS3 Eye） | 同一会话已有 `Camera`、opentrack 的 PS3 Eye 输入或其他采集程序占用 `ps3eye-driver-shm`。关闭占用程序后重试；若上次进程被强杀留下孤儿 `ps3eye-subprocess.exe`，结束该 helper 后重试。 |
| `PS3 Eye helper 已退出 ... no camera found` | 检查 USB 设备是否为 `1415:2000`、视频接口驱动服务是否为 `WinUSB`、是否被其他程序占用。 |
| `等待 PS3 Eye 启动并输出首帧超时` | 可增大 `Camera(startup_timeout=...)`；确认 helper 能单独正常打开 PS3 Eye，并检查 USB 连接和供电。 |
| `读取 PS3 Eye 帧超时` | 可增大 `Camera(timeout=...)` 或 `read(timeout=...)`；如果 helper 仍存活但相机停止出帧，检查 USB 连接和供电。 |
| 在非 Windows 平台导入 `camera` | 本模块仅支持 Windows。 |

## 8. 许可与再分发

- 项目代码许可：FoxSight · 狐瞳 本体代码采用 MIT License，见仓库根目录 `LICENSE`（Copyright (c) 2026 FoxSight contributors）。
- 本模块不随包分发第三方二进制：opentrack 的 `ps3eye-subprocess.exe`、`libusb-1.0.dll` 以及 Code Laboratories 的 CL-Eye 驱动均由用户自行安装。公开再分发或制作安装包时，请勿直接打包这些第三方文件，除非已核对并遵守其各自许可；建议在安装说明中要求用户单独安装 opentrack 和驱动。通用相机使用 Windows 自带驱动，不随包附带驱动。
- 模型与测试图片的许可、来源和再分发要求见 [models/models.md](models/models.md) 与 `detector/license/LICENSE`；便携包保留这些许可文件。
- `camera.py` 与 `cameras.py` 只把帧读到调用方内存，不落盘、不上传、不保存用户影像；录像和数据处理由上层模块负责。公开发布时应避免附带用户录制文件或个人影像。
- 本文档提及的设备名称、驱动名称和第三方项目名称仅用于说明兼容性，不表示其权利人对 FoxSight · 狐瞳 的背书。
