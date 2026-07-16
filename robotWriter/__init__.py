"""
robotWriter — 统一书法机器人平台

三大功能模块：
1. 人脸素描 — 照片 → MediaPipe 人脸检测 + 轮廓提取 → G-code
2. 书法轨迹 — 图片 → SketchRNN LSTM + SAC 强化学习 → G-code
3. 手写板 — 实时压感采集 → G-code → 机械臂控制

共享:
- 统一 DexArm 机械臂控制器
- 统一 G-code 生成/解析工具
- 统一 WebSocket 实时通信
"""

__version__ = "3.0.0"
