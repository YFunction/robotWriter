# Pic2Gcode — 人脸照片转 G-code 系统

将人脸照片自动转换为素描风格的 G-code 文件，可直接用于 CNC 雕刻机、绘图仪等数控设备进行雕刻或绘制。

---

## 项目概览

本项目实现了一条完整的人脸照片→素描→G-code 流水线，核心技术包括：

- **OpenCV** 图像处理与人脸检测
- **MediaPipe** 468 点面部特征点提取
- **SegFace** 深度学习人脸语义分割（基于 EfficientNet + Transformer）
- **Catmull-Rom 样条** 与 **流线填充算法** 生成平滑素描线条
- **PyQt5** 图形用户界面
- **Matplotlib** 3D G-code 轨迹预览

---

## 目录结构

```
Final/
├── GUI.py                      # PyQt5 主界面程序（入口）
├── Pic2Gcode.py                # 图像→简笔画→G-code 核心转换模块
├── SimplePipe.py               # MediaPipe + SegFace 精细人脸素描生成
├── Face_Recognition.py         # OpenCV Haar Cascade 人脸检测与裁剪
├── run_single.py               # SegFace 深度学习模型推理封装
├── test.gcode                  # 示例 G-code 输出
├── readme.md                   # 本文件
│
├── Gview/                      # G-code 可视化工具集
│   ├── main.py                 # 3D 轨迹查看器（matplotlib，WASD 键盘平移）
│   ├── image.py                # G-code → 毛笔笔迹位图渲染器
│   ├── G.gcode                 # 示例 G-code 文件
│   └── long.GCODE              # 长示例 G-code 文件
│
├── network/                    # SegFace 深度学习模型库
│   ├── __init__.py             # 模型工厂函数 get_model()
│   └── models/
│       ├── __init__.py         # 模型类导入
│       ├── segface_celeb.py    # SegFaceCeleb（CelebAMask-HQ 19类分割）
│       ├── segface_lapa.py     # SegFaceLapa（LaPa 数据集）
│       ├── segface_helen.py    # SegFaceHelen（Helen 数据集）
│       ├── transformer.py      # TwoWayTransformer / MLPBlock 注意力模块
│       └── utils_models.py     # 坐标网格 / 变形工具函数
│
└── weights/                    # 预训练模型权重
    ├── efficientnet_celeba_512/
    │   └── model_299.pt        # EfficientNet-b2 SegFace 权重（备选）
    └── mobilenet_celeba_512/
        └── model_299.pt        # MobileNet-v3 SegFace 权重
```

---

## 各模块详解

### 1. `GUI.py` — 桌面应用主入口

基于 **PyQt5** 的图形界面，提供四步操作流程：

| 步骤 | 按钮 | 功能 |
|------|------|------|
| ① | **加载图片** | 选择本地照片并在左侧面板显示 |
| ② | **提取人脸并生成素描** | 自动检测人脸 → 裁剪 → MediaPipe+SegFace 生成素描 → 右侧面板显示 |
| ③ | **导出 G-code** | 将素描二值图转为 G-code 并保存为 `.gcode` 文件 |
| ④ | **预览 G-code** | 调用 `Gview/main.py` 在独立窗口中 3D 预览刀具轨迹 |

- 默认参数：工作区域 100×100 mm，走刀速度 1500 mm/min，下刀速度 1000 mm/min
- 界面采用现代化卡片式设计，支持自适应缩放

### 2. `Pic2Gcode.py` — 核心转换引擎

提供两个核心函数：

- **`generate_sketch(image_path, method)`**：将照片转为简笔画
  - `method='canny'`：Canny 边缘检测（自适应高斯模糊核大小选择）
  - `method='pencil'`：OpenCV 铅笔素描滤镜
  - 后处理：高斯模糊 + 二值化去噪

- **`sketch_to_gcode(sketch_img, output_path, ...)`**：简笔画 → G-code
  - 查找轮廓 → 过滤小轮廓 → 多边形简化（Douglas-Peucker）
  - 坐标缩放映射到机器工作范围
  - 生成标准 G-code：G21（毫米）、G90（绝对坐标）、G0/G1 运动指令、M30（程序结束）
  - 每条轮廓：抬刀→移动到起点→下刀→沿轮廓走刀→抬刀

支持命令行独立调用，参数包括画幅尺寸、切削速度、轮廓过滤阈值等。

### 3. `SimplePipe.py` — 精细人脸素描生成

项目中最核心的素描引擎，结合两种技术：

#### MediaPipe Face Mesh
- 提取 **468 个面部特征点**（眼睛、眉毛、鼻子、嘴唇、脸型轮廓）
- 将脸型轮廓拆分为多段重叠子段，使曲线过渡更自然
- 使用 **Catmull-Rom 样条插值** 进行平滑绘制
- 绘制虹膜/瞳孔及高光点，增加真实感

#### SegFace 深度学习分割
- 调用 `run_single.py` 获取 19 类人脸语义分割 mask
- 绘制 **头发外轮廓**、**眼镜框**、**衣服/衣领** 等区域
- **流线填充算法**（`generate_streamline_fill`）：
  - 基于距离变换的梯度场计算流线方向
  - 高斯平滑使线条连续有规律
  - 双向 RK2 追踪 + 种子点去重
  - 随机选取子段，模拟手绘的疏密变化

#### 关键函数
- `draw_face_sketch_from_image(img_bgr)` —— 从 BGR 图像直接生成白底黑线素描
- `draw_face_sketch_advanced(image_path, output_path)` —— 命令行入口

### 4. `Face_Recognition.py` — 人脸检测

- 使用 OpenCV **Haar Cascade** 分类器检测图片中的人脸
- `crop_largest_face()`：自动选择面积最大的人脸，带 30px 边距裁剪并返回
- 支持命令行独立使用

### 5. `run_single.py` — SegFace 推理封装

- **单例模式**加载模型，避免重复初始化
- 支持 **EfficientNet-b2** 和 **MobileNet-v3** 两种 backbone
- 输入：BGR numpy 数组 → 输出：与原图同尺寸的整数类别分割 mask
- 类别颜色映射（CelebAMask-HQ）：背景、皮肤、鼻子、眼镜、左右眼、左右眉、左右耳、嘴、上下唇、头发、帽子、耳环、项链、颈部、衣服

### 6. `Gview/` — G-code 可视化工具

#### `main.py` — 3D 轨迹查看器
- 解析 G-code 中的 G0（快速移动，红色虚线）和 G1（切削走刀，蓝色实线）
- 支持 G90/G91 绝对/相对坐标模式
- **W/A/S/D/Q/E** 键盘交互：前后左右上下平移视角
- 命令行调用：`python main.py <gcode文件>`

#### `image.py` — 毛笔笔迹渲染器
- 将 G-code 轨迹渲染为位图，模拟毛笔/钢笔笔触
- 支持压力模拟（Z 轴深度映射为笔刷半径）
- 支持速度影响（进给率越快，墨迹越淡）
- 可选纸张纹理叠加效果
- 自动缩放适配画布

### 7. `network/` — 深度学习模型库

基于 **SAM (Segment Anything)** 架构启发的语义分割模型：

- **TwoWayTransformer**：双向交叉注意力 transformer，用于图像特征与语义 token 的信息融合
- **FaceDecoder**：19 个可学习的语义 token（背景、皮肤、头发、眼睛等），通过 transformer 解码为分割图
- **PositionEmbeddingRandom**：基于随机傅里叶特征的 positional encoding
- **SegFaceCeleb / SegFaceLapa / SegFaceHelen**：针对不同数据集的 SegFace 变体
  - Backbone 支持：Swin-Base/SwinV2-Base/SwinV2-Small/SwinV2-Tiny/MobileNet-v3/EfficientNet-v2
- `utils_models.py`：网格坐标生成、tanh 变形变换等辅助工具

### 8. `weights/` — 预训练权重

- `efficientnet_celeba_512/model_299.pt`：在 CelebAMask-HQ 上训练的 EfficientNet-b2 模型（备选）
- `mobilenet_celeba_512/model_299.pt`：MobileNet-v3 版本（默认使用）

---

## 运行方式

### 环境依赖

```
Python 3.10
PyTorch
torchvision
opencv-python
mediapipe
PyQt5
numpy
scipy
pillow
matplotlib
```

### 启动 GUI

```bash
python GUI.py
```

### 命令行使用

```bash
# 照片 → 简笔画 + G-code
python GUI.py

---

## 数据流

```
照片 (JPG/PNG)
    │
    ▼
Face_Recognition.py  →  人脸裁剪
    │
    ▼
SimplePipe.py  ──┬── MediaPipe Face Mesh  →  五官线条
                 ├── SegFace (run_single.py)  →  头发/衣服/眼镜
                 └── 流线填充  →  头发/衣服内部纹理
    │
    ▼
素描二值图 (白底黑线)
    │
    ▼
Pic2Gcode.py  →  轮廓提取 → 坐标缩放 → G-code 输出
    │
    ▼
Gview/main.py  →  3D 轨迹预览
Gview/image.py →  笔迹渲染图
```

---

## 关键技术指标

| 项目 | 说明 |
|------|------|
| 人脸检测 | OpenCV Haar Cascade（正面脸） |
| 特征点 | MediaPipe Face Mesh，468 点 |
| 语义分割 | SegFace，19 类，EfficientNet-b2 backbone，512×512 输入 |
| 曲线平滑 | Catmull-Rom 样条 + scipy B-spline |
| 流线填充 | 距离变换梯度场 + 双向 RK2 追踪 + 高斯平滑 |
| G-code 格式 | G21 (mm) / G90 (绝对) / G0 G1 / M30 |
| GUI 框架 | PyQt5，双面板卡片式布局 |
| 3D 预览 | Matplotlib 3D，WASDQE 键盘交互 |
