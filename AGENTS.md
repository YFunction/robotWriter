# AGENTS.md — robotWriter 统一书法机器人平台

> AI 编码代理的代码库指南 · 测试导向视角

---

## 项目是什么？

**robotWriter** 是一个统一书法机器人平台（v3.0.0），控制 **DexArm 数控机械臂**完成书法创作。包含五大模式：

| 模式 | 输入 → 输出 | 核心算法 |
|------|------------|----------|
| 人脸素描 | 人脸照片 → G-code | MediaPipe + SegFace + OpenCV 轮廓提取 |
| 书法轨迹 | 书法图片 → G-code | SketchRNN LSTM + SAC 强化学习 |
| 文字绘 | 汉字 → G-code | TTF 字体渲染 + 轮廓/骨架 + 扇形排版 |
| 名句 | 诗词 → G-code | 文字绘管线 + ~80 首诗词数据库 |
| 手写板 | 触控笔 → G-code + 机械臂实时跟随 | WebSocket 流式传输 + 压感→Z 深度 |

> 详见各子项目的 README：[robotWriter](robotWriter/README.md) · [faceWrite](faceWrite/README.md) · [realWrite](realWrite/README.md) · [write](write/README.md)

---

## 运行命令

```bash
# robotWriter (主平台) — FastAPI 服务器，端口 8080
cd robotWriter && bash setup.sh --minimal && python3 run.py

# faceWrite (人脸→G-code GUI)
cd faceWrite && python GUI.py

# realWrite (手写板桌面应用)
cd realWrite && python main.py

# write (AI 书法流水线 — 需要两个 conda 环境，见 write/README.md)
cd write && python run_pipeline.py --image <path>
```

**✅ 测试套件已建立。** `robotWriter/tests/` 包含 **272 个测试用例**（10 个文件），100% 通过率。
详见 [TEST_REPORT.md](robotWriter/tests/TEST_REPORT.md)。

---

## 架构分层

### robotWriter 主平台

```
robotWriter/
├── run.py → backend/server.py   ← FastAPI 统一入口 (REST + WebSocket + MJPEG)
├── core/                        ← 共享模块 (配置/数据模型/G-code/机器人控制)
├── pipelines/                   ← 五条处理流水线 (可选导入, try/except)
├── frontend/                    ← 纯静态单页应用 (五 Tab, 无框架)
├── tests/                       ← 272 测试用例 (pytest, 100% 通过)
├── ttf/ outputs/ uploads/       ← 运行时数据
```

**关键设计决策：**
- **单服务器模式**：一个 FastAPI 进程整合全部功能
- **单例配置**：`core/config.py` 中 `get_config()` 返回全局 `AppConfig` 单例，但 GCodeGenerator/RobotController 实例参数需**手动同步**
- **流水线可选导入**：`server.py` 用 `try/except ImportError` 包裹每个流水线
- **外部依赖固定路径**：`../faceWrite/` 和 `../write/` 相对于 `robotWriter/`

### write/ AI 书法流水线 (两阶段)

```
write/                              ← CalliRewrite — ICRA 2024 Best Paper Finalist
├── run_pipeline.py                 ← 一键推理: 图片 → 5步 → G-code
├── write_char.py                   ← 汉字 → TTF渲染 → 6步 → G-code
├── render_chinese.py               ← 训练数据生成 (楷体汉字渲染)
│
├── seq_extract/                    ← Phase 1: LSTM 粗轨迹提取 (TF 1.x, conda: calli_ext)
│   ├── train_phase_1.py            ← QuickDraw 预训练 (batch=12, dec_rnn=256)
│   ├── train_phase_2.py            ← 书法自监督微调 (batch=4, VGG16感知损失)
│   ├── model_common_train.py       ← VirtualSketchingModel (CNN+HyperLSTM+NeuralRenderer)
│   ├── model_common_test.py        ← DiffPastingV3 推理模型
│   ├── rnn.py                      ← SketchRNN LSTM (正交初始化, LayerNorm)
│   ├── test_vectorization.py       ← 单图推理核心 (滑动窗口+光标机制)
│   └── rasterization_utils/        ← 可微神经渲染器 + Gizeh真实渲染器
│
├── rl_finetune/                    ← Phase 2: RL SAC 笔触精调 (PyTorch, conda: calli_rl)
│   ├── try_tianshou.py             ← SAC 训练主脚本 (150 epochs, buffer=2^20)
│   ├── infer_rl.py                 ← RL 推理 (Collector.collect)
│   ├── rl_to_gcode.py              ← 轨迹→G-code (缩放+扇形约束+笔画合并)
│   ├── phase2_to_gcode.py          ← 直接Phase2→G-code (跳过RL)
│   ├── prepare_phase2_data.py      ← Phase1 .npz → Phase2 .npy+.png
│   ├── Callienv/envs/              ← Gymnasium 书法模拟环境
│   │   ├── Callienv.py             ← CalliEnv-v0 (8维obs, 2-3维act, 像素对称差奖励)
│   │   ├── skel_utils.py           ← 骨架EMA更新/全局坐标转换
│   │   └── tools.py                ← 毛笔/椭圆笔/马克笔 几何模型
│   └── MLP/model.py                ← FourierMLP (Fourier特征位置编码)
│
└── tools/                          ← 批量推理/进度检查/可视化辅助脚本
```

**write/ 数据流**：
```
输入图片 → [1] 预处理(256×256) → [2] seq_extract LSTM推理 → .npz (贝塞尔控制点)
        → [3] skel_utils 坐标转换 → .npy (全局贝塞尔坐标)
        → [4] infer_rl SAC推理 → _refined.npz (精调轨迹 N×3)
        → [5] rl_to_gcode → .gcode (扇形工作区约束)
```

---

## 从测试视角看 — 已知风险与边缘情况

### 🔴 严重风险

| 风险 | 位置 | 影响 |
|------|------|------|
| `_worker_loop` 重复定义 | `core/robot_controller.py` ~L230 和 ~L500 各定义一次，后者覆盖前者 | 第一个版本有 `fail_streak` 容错机制，第二个是简化版 → 串口错误时行为不确定 |
| `move_relative` 非原子操作 | `core/robot_controller.py` | `G91 → G0 → G90` 分步执行，任一步失败则机械臂逗留在相对模式 → 后续所有移动异常 |
| 并发文件覆盖 | `pipelines/calligraphy_pipeline.py` + `seq_extract/test.py` | 子进程使用固定文件名 (`tools/input.npz`)，多用户并发互相覆盖中间文件 |
| `shell=True` 命令注入 | `pipelines/calligraphy_pipeline.py`, `write/run_pipeline.py` | `subprocess.run(shell=True)` 风险 |
| `_init_device()` 无响应验证 | `realWrite/src/robot_controller.py` | 发送 6 条初始化指令全部不检查返回值 |
| conda 环境路径硬编码 | `write/` 全部脚本 | Windows 路径 (C:/Windows/Fonts/...) → Linux 下不可用 |
| TensorFlow 1.x 遗留代码 | `seq_extract/` 全目录 | `tf.compat.v1.disable_eager_execution()`, 无 TF 2.x 迁移路径 |
| 子进程无超时控制 | `write/run_pipeline.py` `run_cmd()` + `calligraphy_pipeline.py` | LSTM/RL 推理可能永久挂起，无 timeout 参数 |
| write/ 与 robotWriter 坐标不一致 | `rl_to_gcode.py` vs `face_pipeline.py` | `alpha=0.04` 米 (40mm) vs `machine_width=100` mm，无统一工作区域定义 |

### 🟡 边缘情况

| 场景 | 位置 | 表现 |
|------|------|------|
| 串口设备名非 `/dev/ttyUSB0` | `core/config.py` | 默认端口硬编码，用户需手动在 UI 中选择 |
| 摄像头索引超出范围 | `backend/server.py` | 扫描 `/dev/video0-5`，无设备时行为不确定 |
| 人脸检测失败 | `pipelines/face_pipeline.py` | 三级降级策略覆盖，但 AI 模式 → faceWrite 模式降级时临时文件可能残留 |
| 空输入/极端输入 | `pipelines/text_pipeline.py` | 未对汉字做 Unicode 范围验证，依赖 PIL 渲染能力 |
| 空笔画/极多笔画 | `pipelines/handwriting_pipeline.py` | 无最大点数/笔画数限制 |
| 大文件上传 | `backend/server.py` | 人脸上传无文件大小限制 |
| 多字模式 OOM | `pipelines/text_pipeline.py` | 全量 G-code 拼接在内存中 |
| Canvas 大量笔画重绘 | `frontend/js/app.js` | 全量重绘所有笔画，性能线性衰减 |
| `execute_gcode()` 不等待完成 | `core/robot_controller.py` | 入队后立即返回，调用方无法判断执行完毕 |
| 子进程无超时控制 | `pipelines/calligraphy_pipeline.py` | 可能永久挂起 |

### 🟢 压力测试场景建议

1. **WebSocket 并发连接** — 多个客户端同时连接 `/ws`，测试 `_ws_lock` 和日志广播
2. **快速连续 API 调用** — 对 `/api/calligraphy/run` 快速连续请求，验证并发文件覆盖
3. **大数据量 G-code** — 上传复杂书法图片，生成大 G-code，测试 `execute_gcode` 队列 (maxsize=500)
4. **长时间运行** — 24h+ 连续运行，检测内存泄漏 (日志缓冲区 300 条限制、WebSocket 重连)
5. **串口断开恢复** — 运行时拔掉 USB，测试重连和状态恢复
6. **非法输入模糊测试** — 向各 API 端点发送畸形 JSON、超大 payload、特殊字符

---

## write/ RL 训练参考 (Phase 2 SAC)

### SAC 超参数 (`try_tianshou.py`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| Actor 网络 | `My_MLP(obs_dim, [128,256])` + `ActorProb` | 含可选 Fourier 特征位置编码 |
| Critic 网络 | `My_MLP(obs+act, [128,256,256])` + `Critic` | 双 Q 网络 |
| Actor LR | `3e-5` | 策略学习率 |
| Critic LR | `1e-4` | Q 网络学习率 |
| Tau | `0.005` | 软更新系数 |
| Gamma | `0.9` | 折扣因子 |
| Buffer size | `2^20` (~1M) | 经验回放缓冲区 |
| Batch size | `2^11` (2048) | 训练批大小 |
| Max epoch | `150` | 最大训练轮数 |
| Steps/epoch | `10000` | 每轮环境步数 |
| 环境数 | 4 train + 4 test | DummyVectorEnv 并行 |

### CalliEnv-v0 环境设计

**观察空间 (8 维)**：
```
[period, r, l, theta, curvature, r_prime, vec_x, vec_y]
```
- `period`: 笔画进度 [0,1]，0 = 新笔画开始
- `r`: 笔头半径；`l`: 笔杆长度；`theta`: 笔杆角度
- `curvature`: 曲线曲率；`r_prime`: 半径变化率
- `vec_x, vec_y`: 骨架方向向量

**动作空间**：毛笔 2 维 `[r_prime, theta_prime]`，椭圆笔/马克笔 3 维 `[r_prime, theta_prime, rotate_prime]`

**奖励函数**：
- 步内奖励：鼓励中等笔画宽度 `-0.08 * (1/sqrt(r) - 0.5/sqrt(r_max))^1.5`
- 终止奖励：像素对称差映射 → `80 * (-(rec^0.4 - 0.5) + 0.2)`，范围 [-60, 40]

**工具几何模型** (`tools.py`)：
| 工具类 | 几何 | 动作维度 | 属性 |
|--------|------|----------|------|
| `Writing_Brush` | 圆+三角形笔头 | 2D | r/l 从轮廓距离动态计算 |
| `Ellipse` | 椭圆 (semi-minor+major) | 3D | 支持旋转 |
| `Chisel_Tip_Marker` | 矩形 | 3D | 固定 r/l |

### 训练启动命令

```bash
conda activate calli_rl
cd write/rl_finetune

# 毛笔训练
python try_tianshou.py --train_data_dir ./data/train_data/ --test_data_dir ./data/test_data/ \
    --which_tool brush --logdir ./result/output.log

# 恢复训练
python try_tianshou.py ... --resume_checkpoint ./result/models/demo/xxx.pth
```

---

## 代码约定

- **命名**：snake_case，英文标识符，中文注释
- **配置**：`@dataclass` 嵌套结构，`config.json` 加载时逐字段手动赋值（新增字段需同步更新 `AppConfig.load()`）
- **数据模型**：`dataclass` + `.to_dict()` / `.from_dict()` 序列化
- **错误处理**：API 层用 `HTTPException`；流水线层用 `PipelineResult(success=False, message=...)` 不抛异常；机器人层返回 `bool` + 日志回调
- **线程安全**：`RobotController` 双锁 (`_serial_lock` + `_state_lock`)；`HandwritingPipeline` 单锁
- **日志**：机器人通过 `on_log` 回调广播到 WebSocket；后端 `print()` 带 `[模块名]` 前缀

---

## 坐标系统差异

三条流水线使用**不同的工作区域**，无统一标准：

| 流水线 | 工作区域 | 定义位置 |
|--------|---------|----------|
| `face_pipeline` | 100×100 mm | `machine_width=100` |
| `text_pipeline` | 扇形 r=220-380 mm | `FAN_INNER_R/FAN_OUTER_R` |
| `calligraphy_pipeline` | `alpha=0.04` (米) | 子进程参数 |

**测试要点**：切换模式时确认机械臂不会超出物理限位。

---

## 环境依赖矩阵

| 子项目 | Python 环境 | 关键依赖 | 硬件要求 |
|--------|------------|----------|----------|
| `robotWriter/` | 系统 Python 3.9+ | FastAPI, OpenCV, PySerial, Torch, MediaPipe | DexArm 机械臂 |
| `faceWrite/` | 同上 | OpenCV, MediaPipe, Torch, PyQt5 | 无（可选摄像头） |
| `realWrite/` | 同上 | PyQt5, PySerial | XP-Pen Deco 640 + DexArm |
| `write/seq_extract/` | conda `calli_ext` | **TensorFlow 1.x** (compat mode), Keras 2.10, PyTorch | GPU 推荐 (8GB+ VRAM) |
| `write/rl_finetune/` | conda `calli_rl` | PyTorch 2.1, Tianshou 0.5.1, Gymnasium 0.29 | GPU 推荐 |

**⚠️ 无法在同一 Python 环境中运行全部功能。** `write/seq_extract/` 依赖 TensorFlow 1.x + `disable_eager_execution()`，`write/rl_finetune/` 依赖 PyTorch 2.x + Tianshou，需要两个独立的 conda 环境。

### conda 环境创建

```bash
# Phase 1: LSTM 粗轨迹提取
conda env create -f write/seq_extract/environment.yml -n calli_ext

# Phase 2: RL 精调
conda env create -f write/rl_finetune/environment.yml -n calli_rl
```

### 快速测试（不需要硬件）

```bash
cd robotWriter && pip install -r tests/requirements-test.txt && python -m pytest tests/ -v
# 272 tests, ~11s, 无需机械臂/摄像头/GPU
```
