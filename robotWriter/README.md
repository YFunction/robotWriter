# robotWriter — 统一书法机器人平台

> **v3.0.0** — 五大模式，一个平台，控制 DexArm 数控机械臂完成书法创作。

---

## 功能概览

| 模式 | 输入 | 核心算法 | 输出 |
|------|------|----------|------|
| 人脸素描 | 人脸照片 | MediaPipe 人脸检测 + Selfie Segmentation + OpenCV 轮廓提取 | G-code |
| 书法轨迹 | 书法图片 | SketchRNN LSTM 序列生成 + SAC 强化学习精调 | G-code |
| 文字绘 | 汉字输入 | TTF 字体渲染 + OpenCV 轮廓/骨架提取 + 扇形排版 | G-code |
| 名句 | 诗词数据库 | 同上（文字绘管线）+ 约 80 首经典名句 | G-code |
| 手写板 | 触控笔/鼠标 | 实时压感采集 + WebSocket 流式传输 | G-code + 机械臂 |

**共享基础设施**：DexArm 机械臂串口控制 (115200-8N1) · 统一 G-code 生成/解析 · WebSocket 实时通信

---

## 项目结构

```
robotWriter/
├── run.py                          # 启动入口
├── requirements.txt                # Python 依赖
├── config.json                     # 全局配置
├── setup.sh                        # 一键安装部署脚本
│
├── core/                           # 核心共享模块
│   ├── config.py                   # 配置管理（dataclass 单例）
│   ├── data_models.py              # Point / Stroke / LogEntry / PipelineResult
│   ├── gcode_utils.py              # GCodeGenerator（手写→G-code）+ GCodeParser（解析）
│   └── robot_controller.py         # DexArm 串口控制器（线程安全命令队列）
│
├── pipelines/                      # 五条处理流水线
│   ├── face_pipeline.py            # 人脸 → 素描 → G-code（三级降级策略）
│   ├── calligraphy_pipeline.py     # 书法图片 → LSTM+RL → G-code（五步流水线）
│   ├── text_pipeline.py            # 汉字 → TTF渲染 → 轮廓/骨架 → G-code
│   ├── poems_data.py               # 经典诗词名句数据库（约 80 首）
│   └── handwriting_pipeline.py     # 手写板实时采集 → G-code
│
├── backend/
│   └── server.py                   # FastAPI 统一后端（REST API + WebSocket + 摄像头）
│
├── frontend/                       # Web 前端（单页应用）
│   ├── index.html                  # 五 Tab 切换界面
│   ├── css/style.css               # 全局样式
│   └── js/app.js                   # 前端核心逻辑
│
├── ttf/                            # 字体文件目录（放置 .ttf/.otf 字体）
├── outputs/                        # G-code 输出目录
└── uploads/                        # 上传图片暂存目录
```

### 外部依赖项目

| 目录 | 用途 | 必需？ |
|------|------|--------|
| `../faceWrite/` | 人脸检测模型权重 + SimplePipe 素描生成 | 人脸模式必需 |
| `../write/` | SketchRNN LSTM + SAC RL 模型与训练代码 | 书法/文字/名句模式必需 |

---

## 核心算法详解

### 1. 人脸素描管线 (`face_pipeline.py`)

采用**三级降级策略**，按可用依赖自动选择最优方案。核心是将人脸照片转换为具有手绘质感的素描线稿，再生成可供机械臂雕刻的 G-code 轨迹。

#### Level 1：完整 AI 流水线（torch + MediaPipe + SegFace GAN）

**步骤 1 — 人脸检测与裁剪**

使用 YuNet CNN（OpenCV DNN 后端）或 MediaPipe Face Detection 定位并裁剪出最大人脸区域。

**步骤 2 — 面部关键点检测**

使用 MediaPipe Face Landmarker（基于 `face_landmarker.task` 模型）检测 478 个面部关键点，覆盖脸型轮廓、眉眼、鼻唇、虹膜等全部面部结构。

**步骤 3 — 基于关键点的结构化素描绘制（核心算法）**

将 478 个稀疏关键点按解剖结构分组为预定义的轮廓组：

| 面部结构 | 关键点索引 | 绘制策略 |
|----------|------------|----------|
| 脸型轮廓 | 3 段分段（右颊/下巴/左颊），每段有重叠 | 单笔 Catmull-Rom 样条，分段绘制以避免额头-头发边界的生硬连接 |
| 眉毛 | 左右各 5 个关键点 | 专用眉笔触：B-spline 插值 → 法向随机游走偏移 → 2-4 笔短段叠加，大偏移量模拟毛流感 |
| 眼睛 | 左右各 16 个关键点（含双眼皮线） | 闭合样条曲线 → 2 笔法向偏移叠描 → 双眼皮线用浅灰色（模拟 pencil 轻重） |
| 虹膜与瞳孔 | 左右虹膜中心点 (468/473) | 多段重叠圆弧（50%-85%覆盖） → 实心瞳孔圆 → 白色高光点 |
| 鼻子 | 17 个自定义闭合环 | 2 笔法向偏移叠描，只绘鼻翼和鼻尖轮廓（省略鼻梁，符合素描惯例） |
| 嘴唇 | 外唇 23 点闭合环 + 内唇分上下两条开放线 | 外唇 3 笔叠描（offset_std=1.0，较大偏移模拟柔软质感），内唇 2 笔 |

**"凌乱笔触"（Messy Stroke）算法** — 模拟手绘质感的核心技术：

1. **Catmull-Rom 样条插值**：将稀疏关键点插值为稠密平滑曲线（30 点/段），闭合曲线首尾扩展保证连续性
2. **法向量计算**：中心差分求切线 → 逆时针旋转 90° 得法向量方向
3. **随机游走偏移**：沿法向生成平滑随机游走序列（每步偏移增量 ~N(0, 0.25σ)，累积截断在 ±2.5σ），模拟画家每笔走位的自然偏差
4. **分段叠描**：每笔随机选取曲线的 30%-85% 段，多条短笔触重叠部分因线条叠加而自然加深，形成素描的明暗层次
5. **高斯抖动**（可选）：每点加 N(0, 0.7px) 抖动模拟手部微颤

**步骤 4 — SegFace GAN 语义分割增强**

使用基于 **MobileNet** 的 SegFace 语义分割模型（在 CelebAMask-HQ 数据集上训练，19 类面部区域解析）：

- 识别头发、衣服、耳朵、眼镜等 MediaPipe 关键点无法覆盖的区域
- **轮廓提取**：`findContours` 提取各类别外轮廓 → 样条平滑 → 凌乱笔触绘制
- **流线填充**（Streamline Fill，用于头发/衣服/耳朵内部纹理）：
  1. 距离变换 → Sobel 梯度（指向最近边界）
  2. 梯度旋转 90° 得平行于边界的流场方向
  3. 高斯平滑流场（σ=12px）使方向连续有规律
  4. 规则网格放置种子点（间距 6-18px）+ 随机微抖
  5. 双向 RK2（中点法）沿流场追踪，步长 2.0-2.5px
  6. 每条流线取 8px 短段 + 随机采样子集（避免全画导致过密）
  7. 效果：区域内部生成规律性、不交叉、平行于轮廓的短线条，模拟素描排线

**步骤 5 — 素描 → G-code 转换**

将二值素描图 (白底黑线) 转换为机械臂雕刻轨迹：

1. `cv2.findContours` 提取所有轮廓线
2. 小面积轮廓过滤（< 2px² 去噪）
3. Douglas-Peucker 多边形简化（ε = 0.001 × 轮廓周长）
4. 像素坐标 → 毫米坐标映射（Y 轴翻转，图像左上 → 机器左下）
5. 每条轮廓：G0 抬刀到起点 → G1 下刀 → 沿轮廓逐点 G1 → G0 抬刀
6. 生成标准 Marlin G-code（G21 公制 / G90 绝对坐标）

#### Level 2：faceWrite 基础模式（cv2 + Haar Cascade）

- YuNet CNN 或 Haar Cascade 人脸检测 → 裁剪人脸区域
- OpenCV `pencilSketch` 滤镜（sigma_s=60, sigma_r=0.07, shade_factor=0.05）：基于边缘保持双边滤波 + 对比度拉伸的铅笔素描效果
- 阈值二值化 + 高斯模糊去噪 → 进入 G-code 转换（同 Level 1 步骤 5）

#### Level 3：纯 OpenCV 后备模式

- 无需人脸检测，直接对整个图片应用 `pencilSketch` → 阈值化 → G-code 转换
- 适用于非人脸图片或依赖最小化场景

**背景替换算法**（可选启用，独立于人脸素描管线）：

1. **策略 1**：MediaPipe Selfie Segmentation（轻量级深度学习人像分割模型）→ 高斯羽化 (5×5 kernel) → 与纯白背景合成
2. **策略 2**（回退，纯 OpenCV 肤色识别）：
   - HSV + YCrCb 双色彩空间肤色范围检测（HSV: H∈[0,30], S∈[20,170], V∈[70,255]; YCrCb: Cr∈[133,180], Cb∈[77,130]）
   - 双空间交集取精确肤色蒙版
   - 形态学闭运算（7×7 椭圆核 × 3 次迭代）填补眼/眉/嘴孔洞
   - 膨胀覆盖边缘 + 向头顶方向额外膨胀覆盖头发
   - 最大连通域筛选去除背景噪点
   - 暗色头发补全（亮度 < 80 且与肤色蒙版相邻的像素）
   - 高斯羽化合成白底

### 2. 书法轨迹管线 (`calligraphy_pipeline.py`)

**五步流水线**，复现 ICRA 2024 CalliRewrite 方法：

| 步骤 | 方法 | 算法说明 |
|------|------|----------|
| **[1/5] 预处理** | PIL 图像处理 | 任意尺寸 → 256×256 PNG，白底居中，LANCZOS 重采样 |
| **[2/5] LSTM 粗提取** | SketchRNN (seq2seq VAE) | 基于 `write/seq_extract/test.py`，使用预训练 SketchRNN 模型从书法图片中自回归生成笔画序列坐标（双向 LSTM 编码器 + 自回归 LSTM 解码器 + 混合高斯密度网络 MDN） |
| **[3/5] 坐标转换** | skel_utils 骨架化 | npz 笔画数据 → 全局坐标序列 (npy)，含骨架化 (skeletonization)、窗口平滑 (min_window_size=32)、栅格重采样 (raster_size=128) |
| **[4/5] RL 精调** | SAC (Soft Actor-Critic) | 基于 `write/rl_finetune/infer_rl.py`，使用离线训练的 SAC 强化学习策略，对 LSTM 粗轨迹进行笔触参数精调：笔压变化 (Z 轴深度)、速度曲线优化、笔锋形态修正 |
| **[5/5] G-code 生成** | rl_to_gcode.py | 精调轨迹 → G-code（支持笔画合并 merge_threshold、扇形工作区域适配 inner/outer_radius、Z 轴深度映射） |

**LSTM 模型映射**（按字体自动选择）：

| 字体 | LSTM 模型 | RL 模型 |
|------|-----------|---------|
| 楷书 | `new_train_phase_2` | 自动搜索最新 `.pth` |
| 草书 | `caoshu` | 自动搜索最新 `.pth` |

### 3. 文字渲染管线 (`text_pipeline.py`)

使用 PIL + OpenCV 将汉字渲染为图像，提取轮廓生成 G-code 雕刻轨迹。

| 步骤 | 算法 |
|------|------|
| **字体渲染** | PIL ImageFont 将单个汉字渲染为 256×256 灰度图，自动缩放使字占画布 82%，居中绘制 |
| **轮廓提取** | OpenCV `findContours(RETR_EXTERNAL)` 提取文字外轮廓 → 按面积降序排列 → Douglas-Peucker 多边形简化（ε = 0.002 × 周长） → 小面积噪点过滤（< 2px²） |
| **扇形排版** | 半圆环工作区域（内径 220mm / 外径 380mm，圆心在机械臂原点）→ 逐字沿弧线排列 → 字间距 15% → 自动缩放使字高适配环形高度（最大 160mm） |
| **G-code 生成** | 像素坐标 → 毫米坐标映射（Y 轴翻转，左下原点）→ 每轮廓独立 G0 抬刀/G1 下刀 → 标准 Marlin G-code |

### 4. 手写板管线 (`handwriting_pipeline.py`)

- **实时压感采集**：WebSocket 接收 pointer events（x, y, pressure, tilt, rotation）
- **笔画累积**：pointerdown → pointermove → pointerup 事件流组成 Stroke
- **速度计算**：基于相邻采样点距离和采样间隔自动估算笔速
- **压感→深度映射**：pressure [0,1] 线性映射到 Z 轴深度
- **流式传输**：实时驱动机械臂跟随笔迹运动

### 5. 机械臂控制器 (`robot_controller.py`)

- **通信协议**：DexArm 串口 (115200-8N1)，命令以 `\r\n` 结束
- **线程安全**：命令队列 + 后台发送线程，支持同步/异步两种模式
- **初始化序列**：`M1112` 归零 → `M2000` 直线模式 → `M888 P0` 夹笔 → `G90` 绝对定位
- **G-code 执行**：逐行解析 G0/G1 命令 → 坐标偏移 → 限速 → 串口发送

---

## 环境要求

### 基础环境

| 组件 | 版本要求 |
|------|----------|
| Python | >= 3.8 |
| pip | >= 20.0 |
| 操作系统 | Linux（推荐 Ubuntu 20.04+） |

### Python 依赖 (`requirements.txt`)

```
# Web 框架
fastapi>=0.100.0
uvicorn[standard]>=0.23.0
python-multipart>=0.0.6
websockets>=12.0

# 图像处理
opencv-python>=4.8.0
numpy>=1.24.0
Pillow>=10.0.0

# 机器人控制
pyserial>=3.5

# AI/深度学习
torch>=2.0.0
torchvision>=0.15.0
mediapipe>=0.10.0
scipy>=1.10.0

# 可选：桌面 GUI
PyQt5>=5.15.0
```

### 书法流水线额外依赖（Conda 环境）

书法轨迹模式需要 `write/.venv/` 中的独立 Python 环境，包含：

- **TensorFlow 1.x**（SketchRNN LSTM 模型推理）
- **Tianshou**（强化学习框架）
- **Gymnasium**（RL 环境接口）
- **自定义模块**：`skel_utils`、`Callienv`

> 如果不需要书法轨迹功能，可以跳过此环境配置，其余四个模式不受影响。

### 硬件要求

- **DexArm 机械臂**（或兼容 Marlin 固件的串口设备）
- **USB 摄像头**（可选，用于人脸拍照）
- **串口权限**：用户需在 `dialout` 组中（`sudo usermod -a -G dialout $USER`）

---

## 一键安装部署

项目提供了自动化安装脚本 `setup.sh`，支持**完整安装**和**最小安装**两种模式。

```bash
# 最小安装（仅 Web 服务 + 人脸 + 手写板，无需书法流水线）
bash setup.sh --minimal

# 完整安装（包含书法流水线的 conda 环境配置）
bash setup.sh --full

# 仅检查环境
bash setup.sh --check
```

脚本自动完成：

1. 检测 Python 版本和系统环境
2. 安装 pip 依赖
3. 检查串口设备和权限
4. 创建必要的目录
5. 下载/检查 AI 模型权重文件
6. （完整模式）配置 write conda 环境
7. 生成启动服务脚本

---

## 手动安装步骤

### 1. 安装依赖

```bash
cd robotWriter
pip install -r requirements.txt
```

### 2. 配置人脸检测模型

确保 `../faceWrite/` 目录下存在以下文件：

```
faceWrite/
├── face_detection_yunet_2023mar.onnx    # YuNet 人脸检测模型
├── face_landmarker.task                  # MediaPipe 人脸关键点
├── Face_Recognition.py                   # 人脸检测裁剪
├── SimplePipe.py                         # AI 素描生成
├── Pic2Gcode.py                          # 素描 → G-code
└── weights/
    └── mobilenet_celeba_512/             # SegFace GAN 权重
```

### 3. 配置书法流水线（可选）

```bash
# 确保 ../write/ 目录结构完整
# 确保 ../write/.venv/ 中存在可用的 Python 环境（含 TensorFlow 1.x 等）
# 确保 ../write/seq_extract/ 目录存在 LSTM 模型文件
# 确保 ../write/rl_finetune/result/ 目录存在 RL 模型 .pth 文件
```

### 4. 放置字体文件

将 TTF/OTF 字体文件放入 `ttf/` 目录：

```bash
cp /path/to/楷书.ttf robotWriter/ttf/
cp /path/to/草书.ttf robotWriter/ttf/
```

### 5. 串口权限

```bash
sudo usermod -a -G dialout $USER
# 重新登录后生效
```

### 6. 启动

```bash
python run.py
```

默认监听 `http://0.0.0.0:8080`，浏览器打开即可使用。

---

## 配置说明

编辑 `config.json`：

```json
{
    "host": "0.0.0.0",
    "port": 8080,
    "debug": false,
    "write_root": "../write",
    "facewrite_root": "../faceWrite",
    "output_dir": "./outputs",
    "upload_dir": "./uploads",

    "gcode": {
        "scale": 1.0,
        "origin_x": 0.0,
        "origin_y": 0.0,
        "safe_z": 5.0,
        "max_depth": -2.0,
        "feed_rate": 1000
    },

    "robot": {
        "baud_rate": 115200,
        "connect_timeout": 10.0,
        "command_delay": 0.05,
        "default_port": "/dev/ttyUSB0"
    },

    "face": {
        "machine_width": 100,
        "machine_height": 100,
        "sketch_method": "pencil"
    },

    "calligraphy": {
        "tool": "brush",
        "alpha": 0.04,
        "inner_radius": 230.0,
        "outer_radius": 380.0,
        "merge_threshold": 15.0
    }
}
```

---

## API 参考

### 健康检查

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 返回各模块可用状态 |

### 人脸素描

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/face/upload` | 上传照片 → 完整流水线（支持 bg_removal 参数） |
| POST | `/api/face/sketch` | 仅生成素描（返回 base64 PNG） |
| POST | `/api/face/gcode` | 素描 → G-code |

### 书法轨迹

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/calligraphy/upload` | 上传书法图片 |
| POST | `/api/calligraphy/run` | 运行五步流水线（异步，WebSocket 推送结果） |
| GET | `/api/calligraphy/status` | 查询进度 |

### 文字绘

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/text/fonts` | 获取可用字体列表（含预览） |
| GET | `/api/text/preview` | 生成单字渲染预览 |
| POST | `/api/text/generate` | 文字 → G-code（异步） |
| GET | `/api/text/status` | 查询生成状态 |

### 名句

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/poems/list` | 诗词列表（支持 category/search/page 参数） |
| GET | `/api/poems/{id}` | 诗词详情 |
| GET | `/api/poems/{id}/preview` | 渲染预览 |
| POST | `/api/poems/generate` | 生成 G-code（异步） |

### 手写板

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/handwriting/state` | 画布状态 |
| POST | `/api/handwriting/clear` | 清空 |
| POST | `/api/handwriting/undo` | 撤销 |
| POST | `/api/handwriting/generate` | 生成 G-code |
| POST | `/api/handwriting/streaming/toggle` | 切换流式传输 |

### 机器人控制

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/robot/ports` | 列出可用串口 |
| POST | `/api/robot/connect` | 连接机械臂 |
| POST | `/api/robot/disconnect` | 断开 |
| POST | `/api/robot/home` | 回零 |
| POST | `/api/robot/estop` | 急停 |
| POST | `/api/robot/move` | 相对移动 (dx/dy/dz) |
| POST | `/api/robot/set-origin` | 设定工作原点 |
| POST | `/api/robot/work-height` | 设定纸面高度 |
| POST | `/api/robot/execute-gcode` | 执行 G-code |
| POST | `/api/robot/send-command` | 发送单条指令 |

### G-code 工具

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/gcode/parse` | 解析 G-code → 2D 坐标 |
| GET/POST | `/api/gcode/settings` | 读写 G-code 参数 |
| POST | `/api/gcode/export` | 导出到文件 |

### 摄像头

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/camera/stream` | MJPEG 实时流 |
| POST | `/api/camera/capture` | 拍照（base64 PNG） |
| GET | `/api/camera/status` | 设备诊断信息 |
| POST | `/api/camera/restart` | 重新检测摄像头 |

### WebSocket

| 路径 | 说明 |
|------|------|
| `/ws` | 双向实时通信（日志推送、状态同步、笔迹事件、流水线进度） |

---

## 架构图

```
┌──────────────────────────────────────────────────────────┐
│                     Web 前端 (index.html)                  │
│    人脸素描 │ 书法轨迹 │ 文字绘 │ 名句 │ 手写板              │
└────────────────────────┬─────────────────────────────────┘
                         │ HTTP REST + WebSocket
┌────────────────────────┴─────────────────────────────────┐
│                   FastAPI 后端 (server.py)                 │
│  /api/face/*  /api/calligraphy/*  /api/text/*             │
│  /api/poems/* /api/handwriting/*  /api/robot/*            │
│  /api/camera/*  /api/gcode/*  /ws                        │
└──┬──────────┬──────────┬──────────┬──────────┬───────────┘
   │          │          │          │          │
┌──┴────┐ ┌───┴────┐ ┌───┴────┐ ┌───┴────┐ ┌───┴──────────┐
│ Face  │ │ Calli  │ │ Text   │ │ Poems  │ │ Handwriting  │
│Pipe   │ │Pipe    │ │Pipe    │ │Data    │ │Pipe          │
└──┬────┘ └───┬────┘ └───┬────┘ └───┬────┘ └───┬──────────┘
   │          │          │          │          │
   └──────────┼──────────┼──────────┼──────────┘
              │          │          │
┌─────────────┴──────────┴──────────┴──────────────────────┐
│                     核心共享层                              │
│  RobotController │ GCodeGenerator │ DataModels            │
│  (串口 115200)   │ (坐标映射)     │ (Point/Stroke/Log)     │
└─────────────────────────┬────────────────────────────────┘
                          │ 串口 USB
┌─────────────────────────┴────────────────────────────────┐
│              DexArm 机械臂 (Marlin 固件)                    │
│              G0/G1/G90/G91/G92/M1112/M81                  │
└──────────────────────────────────────────────────────────┘
```

---

## 常见问题

### 人脸模式报错 "无法导入 SimplePipe"

检查 `../faceWrite/` 目录是否完整，确认包含 `SimplePipe.py` 和 `weights/` 目录。

### 书法模式报错 "缺少 .venv 环境"

书法轨迹需要 `write/.venv/` 中的独立 Python 环境。如果不需要此功能，其他四个模式不受影响。

### 机械臂无法连接

1. 检查串口设备：`ls /dev/ttyUSB* /dev/ttyACM*`
2. 检查权限：`sudo usermod -a -G dialout $USER` 后重新登录
3. 确认机械臂已上电且固件正常

### 摄像头不可用

1. 检查设备：`ls /dev/video*`
2. 安装 v4l-utils：`sudo apt install v4l-utils`
3. 测试：`v4l2-ctl --list-devices`

---

## 许可证

本项目整合了多个开源项目：

- `faceWrite/` — 人脸素描生成（MediaPipe + SegFace）
- `write/` — CalliRewrite (ICRA 2024) 书法轨迹提取（SketchRNN + SAC RL）
- `robotWriter/` — 统一平台整合代码

## 📜 原项目版权

- `faceWrite/` — 人脸素描生成
- `write/` — CalliRewrite (ICRA 2024) 书法轨迹提取
- `realWrite/` — 手写板机械臂控制系统
- `seq_extract/` — 基于 SketchRNN 的 LSTM 序列提取
