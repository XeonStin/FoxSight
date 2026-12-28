# FoxSight · 狐瞳 — 人脸关键点模型说明

本文档说明 FoxSight · 狐瞳 的 `landmarks.py` 所使用的两种轻量人脸关键点模型、接口、预处理与解码原理、模型来源、授权归属、校验值及再分发注意事项。

`landmarks.py` 只做一件事：**在调用方已经给出的灰度人脸框内做关键点推理，返回 9 个固定顺序的点**。它不做人脸检测、姿态估计、跟踪、摄像头采集或任何网络访问；摄像头采集由 `camera.py` 或调用方程序负责，PS3 Eye 适配见 [camera.md](../camera.md)。

## 1. 目录结构

```text
.
├── landmarks.py                              # API: Landmarks(model, device).predict(gray, box)
└── models/
    ├── models.md                             # 本文件
    ├── osf_lm_model1/
    │   └── lm_model1_opt.onnx                # OpenSeeFace lm_model1（66 点热图模型）
    ├── mp_facemesh/
    │   └── mediapipe_face_mesh_478.onnx      # MediaPipe Face Landmarker 478 点 ONNX 转换版
    ├── licenses/
    │   ├── OpenSeeFace-LICENSE.txt           # BSD 2-Clause
    │   └── MediaPipe-LICENSE.txt             # Apache License 2.0（官方仓库原文）
    ├── testdata/
    │   └── astronaut.png                     # 公开静态测试照片（NASA 公有领域）
    └── scripts/
        └── download_models.py                # 仅标准库；下载 + 字节数/SHA-256 校验
```

每个下载文件放在各自独立目录中，下载脚本单独放在 `models/scripts/`；脚本不会执行任何下载到的文件。

## 2. 快速使用

```python
import cv2
from landmarks import Landmarks

gray = cv2.cvtColor(cv2.imread("models/testdata/astronaut.png"), cv2.COLOR_BGR2GRAY)

lm = Landmarks("osf", "cpu")        # model: "osf" | "mp"; device: "cpu" | "gpu"
points, confidence = lm.predict(gray, (177, 66, 95, 95))  # box = (x, y, w, h)，类似 Haar 框
# points: np.float32, shape (9, 2), 原图像素坐标 (x, y)
# confidence: Python float, 0.0 .. 1.0
```

- `gray`：整幅原始灰度图，必须是 `numpy.ndarray`、二维 `(H, W)`、`dtype=uint8`。三通道彩色图、`float` 灰度会直接抛出异常，不做隐式转换。
- `box`：`(x, y, w, h)`，单位为 `gray` 像素；允许框略微超出图像边界（内部会裁剪到图像内）；要求 `w > 0, h > 0` 且与图像有交集。
- 返回值永远是 `(points, confidence)` 二元组；**不会**因为置信度低而返回 `None` 或空数组。是否接受结果由调用方按阈值判断。输入非法、模型缺失/校验失败、设备不可用时抛出异常。
- 返回点会被裁剪到图像有效范围 `[0, W-1] × [0, H-1]`，保证不出现负坐标或越界坐标。
- 模块导出常量：`POINT_NAMES`、`OSF_INDICES`、`MP_INDICES`、`INDEX_TABLE`、`OSF_CONFIDENCE_THRESHOLD`、`MP_CONFIDENCE_THRESHOLD`；实例属性 `model`、`device`、`providers`（实际激活的 ORT provider 元组，便于检查是否真的用了 DirectML）。

```python
threshold = 0.60 if lm.model == "osf" else 0.50
if confidence >= threshold:
    ...  # 使用 points
```

## 3. 输出点顺序、各模型原始索引与建议阈值

“图像左”= **画面左侧（x 较小的一侧，观看者视角）**，不是被摄者自身的左眼/左嘴角；对于未镜像的照片/摄像头画面，它就是被摄者的右侧。坐标原点在图像左上角，+x 向右，+y 向下。

| 输出索引 | 含义 | 字段名 | OSF 模型原始索引 | MediaPipe 原始索引 |
|---:|---|---|---:|---:|
| 0 | 鼻尖 | `nose_tip` | 30 | 1 |
| 1 | 下巴 | `chin` | 8 | 152 |
| 2 | 图像左眼外角（x 较小） | `image_left_eye_outer` | 36 | 33 |
| 3 | 图像右眼外角（x 较大） | `image_right_eye_outer` | 45 | 263 |
| 4 | 图像左嘴角 | `image_left_mouth_corner` | 58 | 61 |
| 5 | 图像右嘴角 | `image_right_mouth_corner` | 62 | 291 |
| 6 | 图像左眼内角 | `image_left_eye_inner` | 39 | 133 |
| 7 | 图像右眼内角 | `image_right_eye_inner` | 42 | 362 |
| 8 | 鼻梁上部（两眉/两眼之间偏上） | `upper_nasal_bridge` | 28 | 6 |

选点说明：

- OSF 66 点布局：`0..16` 脸轮廓（`8` 下巴），`17..26` 眉毛，`27..30` 鼻梁到鼻尖（`27` 鼻根、`28` 鼻梁上部、`29` 鼻梁中下部、`30` 鼻尖），`31..35` 鼻底，`36..41` 图像左眼，`42..47` 图像右眼，`48..57` 外唇，`58..65` 内唇及嘴角。OSF 眼睛四角与嘴角采用 `36/45/39/42/58/62`；其中嘴角选用内唇/嘴角点 `58/62`，比外唇轮廓点更贴合嘴角。
- MediaPipe 478 点布局：`1` 鼻尖，`152` 下巴，`33/133/362/263` 依次为左眼外角/左眼内角/右眼内角/右眼外角（按画面左右），`61/291` 嘴角，`6` 为上鼻梁（`[168, 6, 197, 195, 5, 4]` 鼻梁链中的上部，`168` 更靠鼻根/眉心，`197/195/5/4` 逐渐向下到鼻尖）。
- 两个模型都返回同样的 9 点顺序，可直接用于 PnP/姿态模块。

### 建议阈值

| 后端 | `confidence` 定义 | 建议阈值 | 说明 |
|---|---|---:|---|
| `osf` | 66 个热图峰值分数（各自裁剪到 `[0,1]`）的算术平均 | **0.60** | 与 OpenSeeFace 官方默认阈值一致；公开测试照片约 0.868，空白/背景/噪声约 0.26–0.44 |
| `mp` | 人脸存在 logit 经 sigmoid 后的概率 | **0.50** | 与 MediaPipe 默认人脸存在阈值一致；公开测试照片 1.000，空白/背景/噪声 ≈ 0.000 |

注意：

- `mp` 置信度高度饱和（人脸输入约为 1.0，非人脸约为 0.0），适合做硬门控，不适合当连续的“关键点质量分数”。
- 两者都不是活体/防伪检测：倒置或明显异常的人脸仍可能获得高分并超过阈值。阈值只用于过滤明显的非人脸输入。
- 低置信度时仍返回 9 个点；调用方应自行做阈值和几何一致性检查（例如左右眼距离、点的边界检查等）。

## 4. 模型来源、版本、授权与校验值

`landmarks.py` 在创建 `Landmarks` 时会按本节给出的 SHA-256 校验本地模型文件；文件缺失或校验不匹配时抛出异常，拒绝加载被修改或损坏的模型。

### 4.1 OpenSeeFace `lm_model1`

- 上游仓库：<https://github.com/emilianavt/OpenSeeFace>，固定提交 `50c09741897010faad721a218b2bbe14ecad6251`。
- 仓库内文件：`models/lm_model1_opt.onnx`；ONNX 接口：输入 `input` `[N, 3, 224, 224]` float32，输出 `output` `[N, 198, 28, 28]` float32（66 个热图 + 66 个 x 偏移 + 66 个 y 偏移）。
- 随包路径：`models/osf_lm_model1/lm_model1_opt.onnx`，4,842,329 字节，SHA-256 `5bec42b298a24142cdb249a7256d65bc3fc0fbc673fa1752a64f4d7164719c9f`。
- 模型选择：OpenSeeFace README 将 model 0 描述为“非常快、精度较低”，model 1 为“稍慢、精度更好”。本项目随包提供 `lm_model1`，不包含 `lm_model0`。
- 许可与归属：**BSD 2-Clause**，上游 README 说明代码与模型均按 BSD 2-Clause 分发；Copyright (c) 2019, Emiliana。许可原文见 `models/licenses/OpenSeeFace-LICENSE.txt`（1,364 字节，SHA-256 `28612834d7ca038a9009550e3869a67e6be3a87c238d997f58c0907e08744146`）。

### 4.2 MediaPipe FaceMesh 478 点（官方模型的 ONNX 转换版）

- 官方来源：Google MediaPipe [Face Landmarker 任务包](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)。
  - 任务包大小 3,758,596 字节，SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`。
  - 任务包内的 `face_landmarks_detector.tflite`：2,553,590 字节，SHA-256 `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5`，即 Face Mesh V2 关键点网络。模型卡：<https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf>。
- ONNX 转换来源：<https://github.com/masad-afk/face-models>，固定提交 `42b7c495602ff24df2b9d1f1f669cb62a36480fb`，文件 `mediapipe_face_mesh_478.onnx`。
  - 按该仓库 README：由上述 `face_landmarks_detector.tflite` 使用 `tf2onnx 1.16` 在 ONNX opset 13 下直接转换；只做格式转换，没有重新训练或引入新权重。
  - 随包路径：`models/mp_facemesh/mediapipe_face_mesh_478.onnx`，4,921,002 字节，SHA-256 `c2f4f3c1c7c267b8c231ad526aad88ea2d9da1f80933f928fbcc27a14903c028`（与该转换仓库 README 标称值一致）。
  - ONNX 接口：输入 `input_12` `[N, 256, 256, 3]` float32 RGB，像素范围 `[0, 1]`；输出 `Identity` `[N, 1, 1, 1434]`（478 × (x, y, z)，x/y 为 256×256 输入裁剪内像素坐标）、`Identity_1` `[N, 1, 1, 1]`（人脸存在 logit）、`Identity_2` `[N, 1]`（本模块未使用）。
- 许可与归属：**Apache License 2.0**（Google MediaPipe；Face Mesh V2 模型卡声明）。许可原文取自官方仓库 `google-ai-edge/mediapipe` 标签 `v0.10.14` 的 `LICENSE`，保存为 `models/licenses/MediaPipe-LICENSE.txt`（12,331 字节，SHA-256 `8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8`）。
- 模型卡使用限制：不用于人脸识别/身份识别，不用于生命关键决策；本模块仅用于人脸关键点定位。

### 4.3 测试照片

- 随包路径：`models/testdata/astronaut.png`，512×512、8-bit RGB PNG，791,555 字节，SHA-256 `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5`。
- 来源：<https://github.com/scikit-image/scikit-image> 标签 `v0.19.3` 的 `skimage/data/astronaut.png`；下载脚本通过固定标签的 jsDelivr 镜像或 GitHub 原始地址获取。
- 内容与权利归属：宇航员 Eileen Collins 的 NASA 官方肖像。NASA 作品属于美国政府作品，通常处于公有领域；scikit-image 仅作为公开镜像来源。该照片仅作为公开静态测试素材，不包含使用者数据。

## 5. 预处理与置信度定义

### 5.1 `osf`（OpenSeeFace lm_model1）

1. 以输入框 `(x, y, w, h)` 为基础，按 OpenSeeFace 官方方式外扩：左右各 `int(w * 0.1)`，上下各 `int(h * 0.125)`，并裁剪到图像边界。
2. 裁剪灰度 ROI → 复制为 3 通道 RGB → `cv2.resize(..., (224, 224), INTER_LINEAR)` → 缩放到 `[0,1]` → 按 ImageNet 均值 `(0.485, 0.456, 0.406)`、标准差 `(0.229, 0.224, 0.225)` 归一化 → `NCHW` float32。
3. 模型输出 `[198, 28, 28]`：
   - 通道 `0..65` 为 66 个关键点热图，每个取 `argmax` 得到峰值分数和 28×28 网格位置；
   - 通道 `66..131` 为 OpenSeeFace 命名的 `t_off_x`（实际对应**行方向偏移**），通道 `132..197` 为 `t_off_y`（**列方向偏移**）；
   - 偏移解码：`offset = 223 * logit(p) / 16`，其中 `p` 裁剪到 `[1e-7, 1-1e-7]`；
   - 网格解码：`row = idx // 28`，`col = idx % 28`；`x_rel = 223 * col/27 + offset(col 方向)`，`y_rel = 223 * row/27 + offset(row 方向)`；再按 ROI 的 x/y 缩放映射回原图（与 OpenSeeFace `tracker.py` 的 row/col 约定一致）。
4. 置信度：66 个峰值分数裁剪到 `[0,1]` 后求平均。原始峰值可能略大于 1，已在计算前裁剪。

该模型对框的大小/位置有一定敏感性：同一人脸换成不同大小、位置或长宽比的框时会产生数像素级的点位变化。调用方仍应尽量提供稳定、紧致的人脸框。

### 5.2 `mp`（MediaPipe Face Landmarker 478 点）

1. 取框与图像的交集（支持框略微越界），以交集框中心为中心，取边长 `side = round(1.5 * max(box_w, box_h))` 的正方形 ROI（与官方 Face Landmarker “1.5 倍人脸长边”的裁剪比例一致）；在图像内平移以完整容纳该正方形，最大不超过 `min(W, H)`。
2. 裁剪灰度 ROI → 复制为 3 通道 RGB → `cv2.resize(..., (256, 256), INTER_LINEAR)` → 除以 255 得到 `[0,1]` RGB float32 → `NHWC`（`[1, 256, 256, 3]`）。
3. 模型输出 `Identity` 的 478×3 中取前两列作为 256×256 裁剪内像素坐标，乘以 `side / 256` 并加 ROI 左上角，映射回原图。
4. 置信度：`sigmoid(Identity_1)`，数值稳定实现。
5. **未做眼线旋转对齐**：完整 MediaPipe 管线会先用检测器关键点/首轮关键点把双眼旋转到水平再裁剪；本模块只做“已定位框内推理”，不引入检测/姿态/跟踪，因此使用轴对齐正方形 ROI。对正面、轻微滚转的人脸效果良好；大角度头部滚转时精度会下降。

该模型对框大小/位置较稳健；调用方仍应尽量提供紧致的人脸框。

## 6. CPU / GPU 模式、单线程与“禁止静默回退”

- 依赖见根目录 `requirements.txt`：参考环境为 Python 3.11.9 x64、`onnxruntime-directml 1.22.0`（导入名仍为 `onnxruntime`）、`numpy 1.26.4`、`opencv-python 4.11.0.86`。
- 每个 session 的 `SessionOptions` 均为：`intra_op_num_threads = 1`、`inter_op_num_threads = 1`、`execution_mode = ORT_SEQUENTIAL`、`graph_optimization_level = ORT_ENABLE_ALL`，满足单线程/串行执行配置；`predict()` 内另有实例级锁，避免同一实例并发进入 `session.run`。
- `device="cpu"`：显式传 `providers=["CPUExecutionProvider"]`；初始化后检查 `session.get_providers() == ["CPUExecutionProvider"]`，否则报错。
- `device="gpu"`：
  1. 先检查 `ort.get_available_providers()` 是否包含 `DmlExecutionProvider`；不包含直接 `RuntimeError`，提示改用 CPU 或安装 DirectML 版，**不会**改用 CPU。
  2. 显式传 `providers=[("DmlExecutionProvider", {"device_id": 0})]`；DirectML session 创建失败（无兼容 GPU/驱动、DLL 缺失等）直接 `RuntimeError`，保留底层错误原因，**不会**捕获后重试 CPU。
  3. 初始化后检查 `session.get_providers()[0] == "DmlExecutionProvider"`；不是则报错。
  4. 实例属性 `providers` 暴露实际 provider 元组：`('DmlExecutionProvider', 'CPUExecutionProvider')`。第二个 `CPUExecutionProvider` 是 ORT 自动追加的默认 CPU EP（供形状/辅助节点使用及兼容不支持 DML 的节点），不是本模块的降级逻辑。
- 模块在以下三种情况下都会抛出 `RuntimeError`，没有静默回退：缺少 DML provider、DML session 初始化失败、请求 DML 但返回的 provider 首位不是 DML。

### 关于 ORT 内部节点划分

即使主 provider 是 DirectML，ORT 仍可能把少量节点放到其内部的 CPU EP（初始化时 ORT 会打印 `Some nodes were not assigned to the preferred execution providers...` 警告）。在参考环境（`onnxruntime-directml 1.22.0`，`ORT_ENABLE_ALL` profiling）中的典型 kernel 分配如下：

| 后端（GPU 模式） | 实际 kernel 统计 | 说明 |
|---|---|---|
| `mp` | DML 222，CPU 0 | 全部算子都在 DirectML 上执行 |
| `osf` | DML 194，CPU 52 | CPU 侧为 18 个 Conv + 2 个 FusedConv + 14 个 ReorderInput + 14 个 ReorderOutput + 2 个 Slice + 2 个 Concat；主要是 ORT DML EP 对部分分组/深度卷积节点及切片/拼接的划分与布局转换 |

这是 `onnxruntime-directml` 的 DML EP 对具体算子能力/代价的自动划分，不是本模块的静默整会话回退，且 ORT 会打印警告；推理结果在浮点误差范围内与 CPU 一致。若部署要求“所有算子都必须跑在 DirectML 上”，请选 `model="mp"`；`osf` 在 GPU 模式下仍以 DML 为主，但无法保证 100% 节点在 GPU。参考环境中 OSF 的 GPU 模式可能不比 CPU 更快，MP 的 GPU 模式明显更快（见第 7 节）。

## 7. 参考测试与性能数据

- 测试照片：`models/testdata/astronaut.png`（512×512）。
- 测试框：`(177, 66, 95, 95)`。该框使用 OpenCV Haar 级联 `haarcascade_frontalface_default.xml`（`detectMultiScale(gray, 1.1, 5, minSize=(60, 60))`）定位，仅用于生成测试输入；`landmarks.py` 本身不包含检测逻辑。
- 参考环境：Python 3.11.9 x64、numpy 1.26.4、opencv-python 4.11.0.86、onnxruntime-directml 1.22.0；CPU 单线程，GPU 为 DirectML `device_id=0`。`predict()` 计时包含灰度转 RGB、缩放、归一化、推理和后处理，预热 5 次后取 100 次平均。

| 后端 | 设备 | 实际 providers | 初始化耗时 | `predict` 平均耗时 | 置信度 |
|---|---|---|---:|---:|---:|
| `osf` | cpu | `('CPUExecutionProvider',)` | 25 ms | 6.0 ms | 0.868426 |
| `osf` | gpu | `('DmlExecutionProvider', 'CPUExecutionProvider')` | 253 ms | 7.5 ms | 0.868426 |
| `mp` | cpu | `('CPUExecutionProvider',)` | 38 ms | 8.5 ms | 1.000000 |
| `mp` | gpu | `('DmlExecutionProvider', 'CPUExecutionProvider')` | 128 ms | 3.3 ms | 1.000000 |

耗时仅为参考环境结果，会随 CPU、GPU、驱动和 ONNX Runtime 版本变化。

- CPU 与 GPU 的 9 点坐标最大差异：OSF `1.5e-5 px`，MP `4.6e-5 px`（浮点舍入级别）；置信度差异 ≤ `1.2e-7`。
- 空白图/背景/噪声探测：OSF 置信度 0.26–0.44，MP ≈ 0.0；倒置或明显异常的人脸仍可能获得高分（见第 3 节），阈值不能当作活体检测。

测试图上两种后端的 9 点输出（原图像素坐标，四舍五入到 0.01 px，可用于回归比对）：

| 输出索引 | 含义 | OSF (`lm_model1`) | MediaPipe 478 |
|---:|---|---|---|
| 0 | 鼻尖 | (224.06, 125.47) | (223.97, 130.76) |
| 1 | 下巴 | (220.78, 175.58) | (220.75, 175.84) |
| 2 | 图像左眼外角 | (194.90, 101.43) | (195.86, 101.27) |
| 3 | 图像右眼外角 | (255.74, 105.61) | (255.13, 104.08) |
| 4 | 图像左嘴角 | (200.66, 137.89) | (202.97, 139.75) |
| 5 | 图像右嘴角 | (245.68, 139.18) | (244.36, 141.22) |
| 6 | 图像左眼内角 | (213.80, 103.23) | (214.34, 104.11) |
| 7 | 图像右眼内角 | (237.25, 104.83) | (236.24, 105.35) |
| 8 | 鼻梁上部 | (224.71, 111.78) | (225.21, 107.38) |

两套后端在测试图上的 9 点平均距离约 2.2 px（最大约 5.3 px，在鼻尖；其余点约 0.3–4.4 px），全部落在正确五官位置。

## 8. 下载与校验脚本

脚本：`models/scripts/download_models.py`（仅使用 Python 标准库；不执行任何下载内容）。

```bash
# 只校验本地文件，不联网、不下载
python models/scripts/download_models.py --check

# 下载缺失/校验失败的文件（已存在且校验通过则跳过）
python models/scripts/download_models.py

# 强制重新下载全部文件
python models/scripts/download_models.py --force
```

行为：

- 每个资产固定到一个提交/标签，并记录精确字节数与 SHA-256；下载先写入同目录临时 `.part` 文件，字节数与 SHA-256 都匹配后才 `os.replace` 到最终路径，验证失败不会留下污染文件。
- 优先使用 `cdn.jsdelivr.net` 的固定提交镜像，失败时再尝试 `raw.githubusercontent.com` 原始地址（逐个打印 URL 与重试原因，不静默）。
- 5 个资产：OSF 模型、OSF 许可、MediaPipe ONNX、MediaPipe 许可、测试照片，分别放在 `models/` 下独立目录。
- 维护发布包时，先运行 `--check` 确认本地资产字节数与 SHA-256 全部匹配；该模式不联网。只有缺失或校验失败时才运行下载命令。

## 9. 使用边界与限制

- 只接收已定位的灰度人脸框；不做检测、姿态、跟踪、活体检测、摄像头访问或上传。
- 输入仅支持二维 `uint8` 灰度图；彩色帧请先由调用方转灰度。`box` 应来自 Haar/YuNet 等人脸框（紧致框即可）；半张脸、遮挡脸、倒置脸等异常输入不会被检测逻辑拦截，只会体现为低置信度或错误点位。
- `osf` 的裁剪/映射严格遵循 OpenSeeFace，但 OpenSeeFace 的 66 点本身是面向动画驱动的近似布局；`mp` 的 478 点是 MediaPipe 标准网格。两者点位定义天然有约 1–5 px 差异，阈值和下游几何参数应对所选后端分别标定。
- `mp` 未做眼线旋转对齐（否则会引入检测/姿态步骤）；大滚转角度下请转向使用 `osf` 或自行先旋转 ROI。
- 置信度语义见第 3 节，不可当作跨模型的统一质量分数，也不能用于活体/防伪判断。
- 模型许可与使用边界见第 4 节和第 10 节；如再分发，请保留 `models/licenses/` 下的许可文本。

## 10. 许可、归属与再分发

### 10.1 本项目许可

FoxSight · 狐瞳 本体代码采用 MIT License，见仓库根目录 `LICENSE`（Copyright (c) 2026 FoxSight contributors）。第三方模型与素材保留各自许可，不受本项目 MIT 许可覆盖。

### 10.2 随包第三方资产清单

| 资产 | 来源与归属 | 许可 | 随包许可文件 |
|---|---|---|---|
| `models/osf_lm_model1/lm_model1_opt.onnx` | Emiliana / OpenSeeFace，固定提交 `50c09741897010faad721a218b2bbe14ecad6251` | BSD 2-Clause | `models/licenses/OpenSeeFace-LICENSE.txt`（1,364 字节，SHA-256 `28612834d7ca038a9009550e3869a67e6be3a87c238d997f58c0907e08744146`） |
| `models/mp_facemesh/mediapipe_face_mesh_478.onnx` | Google MediaPipe Face Landmarker（Face Mesh V2）；ONNX 转换：masad-afk/face-models，固定提交 `42b7c495602ff24df2b9d1f1f669cb62a36480fb` | Apache License 2.0 | `models/licenses/MediaPipe-LICENSE.txt`（12,331 字节，SHA-256 `8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8`） |
| `models/testdata/astronaut.png` | NASA 官方肖像（Eileen Collins）；scikit-image `v0.19.3` 公开镜像 | NASA 作品通常为美国政府公有领域作品 | 无单独许可文件；来源与说明见 4.3 |

### 10.3 再分发注意事项

1. **保留许可文本与版权声明。** 再分发模型或包含模型的软件包时，必须原样保留 `models/licenses/OpenSeeFace-LICENSE.txt` 与 `models/licenses/MediaPipe-LICENSE.txt`，并在文档或“关于”页面中保留 OpenSeeFace 的版权声明（Copyright (c) 2019, Emiliana）与 MediaPipe 的 Apache-2.0 归属。BSD 2-Clause 要求源码和二进制再分发均保留版权声明、条件与免责声明；以二进制形式分发时，还应在随附文档或材料中重现这些内容。
2. **标明 MediaPipe ONNX 为转换版本。** `mediapipe_face_mesh_478.onnx` 是官方 `face_landmarks_detector.tflite` 的格式转换版，并非 Google 官方直接发布的 ONNX 文件。再分发时建议注明“由官方 TFLite 转换，未经重新训练”，并保留转换来源 `masad-afk/face-models` 的提交号；不要使用 Google、MediaPipe 的商标或暗示其背书。Apache-2.0 下如上游分发包含 `NOTICE` 文件，再分发时还应保留相应归属声明。上文所列 Google 官方 `face_landmarker.task` v1 包内没有单独的 `NOTICE` 文件。
3. **遵守模型使用边界。** MediaPipe Face Mesh V2 模型卡明确不用于人脸识别/身份识别，不用于生命关键决策；本项目也只将模型用于人脸关键点定位。基于本项目构建的产品不应宣称模型本身提供活体检测或身份认证能力。
4. **测试照片的署名与替换。** `astronaut.png` 来自 NASA 公共肖像，再分发时建议保留来源与 NASA 公有领域说明，且不得暗示 NASA 或照片人物为项目背书。若对肖像权、NASA 标识使用或商业发布有额外合规要求，建议在正式发布包中替换为自有测试图。
5. **不得附带用户数据。** 公开发布包不应包含 `sessions/`、用户录制视频、人脸图像、日志或其他个人数据；仓库中的公开测试照片仅用于离线推理验证。
6. **第三方检测器同样保留许可。** 仓库中的 `detector/yunet/face.onnx` 为 OpenCV Zoo 2023mar 的 YuNet 人脸检测模型（SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`），许可为 MIT，许可原文见 `detector/license/LICENSE`（SHA-256 `c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958`）。该模型不属于 `models/`，但随完整项目分发时同样应保留其版权与许可声明。
