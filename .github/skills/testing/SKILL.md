---
name: testing
description: "Use when: testing robotWriter — 编写压力测试、边缘测试、模糊测试；发现边界条件和并发问题；验证机械臂 G-code 安全性。覆盖 FastAPI 端点、WebSocket、串口通信、流水线鲁棒性。"
---

# robotWriter 测试技能

## 测试方法论

本项目是一个**硬件相关的机器人控制系统**，测试需覆盖三个层次：

| 层次 | 关注点 | 方法 |
|------|--------|------|
| 单元层 | 数据模型/工具函数/G-code 生成 | 纯 Python 单元测试 (pytest)，可无硬件运行 |
| 集成层 | API 端点/WebSocket/流水线端到端 | FastAPI TestClient + 模拟串口 |
| 系统层 | 真实硬件/长时间运行/并发 | 需要 DexArm + 手写板硬件 |

## 测试入口点

### API 端点清单（用于压力测试）

| 端点 | 方法 | 关键参数 | 风险 |
|------|------|----------|------|
| `/api/face/upload` | POST | `image` (文件), `bg_removal`, `machine_width`, `feed_rate` | 无大小限制、三级降级边界 |
| `/api/calligraphy/upload` | POST | `image` (文件) | 文件类型未校验 |
| `/api/calligraphy/run` | POST | `filename`, `brush_type`, `alpha` | 并发文件覆盖 |
| `/api/text/fonts` | GET | — | TTF 目录不存在时行为 |
| `/api/text/preview` | POST | `text`, `font`, `render_size` | 空文本/超长文本 |
| `/api/text/generate` | POST | `text`, `font`, `machine_width`, `feed_rate` | 大量文字 OOM |
| `/api/poems/*` | GET | `category`, `query`, `index` | SQL 注入？(实际是列表查询) |
| `/api/handwriting/gcode` | POST | `strokes`, `machine_width`, `work_height` | 空笔画/畸形 JSON |
| `/api/handwriting/clear` | POST | — | 并发清除+写入竞态 |
| `/api/robot/connect` | POST | `port`, `baudrate` | 无效端口/已连接状态 |
| `/api/robot/status` | GET | — | 断开时状态快照正确性 |
| `/ws` | WebSocket | — | 并发连接/断线重连/消息风暴 |

### 流水线边界条件

1. **face_pipeline**: 无人脸 / 多人脸 / 侧脸 / 遮挡 / 极小图(1×1) / 超大图 / 非图片文件 / 灰度图 / RGBA 图
2. **calligraphy_pipeline**: 空白图 / 非书法图 / 极小图 / 损坏 PNG / conda 环境缺失 / 子进程超时
3. **text_pipeline**: 空字符串 / 单字 / 100+ 字 / 生僻字 / emoji / 混合中英文 / TTF 缺失
4. **handwriting_pipeline**: 0 笔画 / 单点笔画 / 极快速度移动 / 负压感 / 超时无事件
5. **robot_controller**: 无效端口号 / 已占用端口 / 运行时拔线 / 发送非 G-code 命令 / 队列满

### 压力测试关键指标

- **WebSocket 并发**: 10+ 客户端同时连接，日志广播延迟
- **API 吞吐**: 100 QPS 持续 1 分钟（单端点 / 混合端点）
- **G-code 队列**: 发送 500+ 条指令（队列上限），测试溢出行为
- **长时间运行**: 24h+ WebSocket 连接保持，检测内存/文件描述符泄漏
- **快速重连**: 1s 间隔反复连接/断开串口 100 次

## 代码库中已知问题清单

测试时应重点验证以下问题是否已修复：

- [ ] `core/robot_controller.py`: `_worker_loop` 重复定义（仅保留第一个版本含 fail_streak）
- [ ] `core/robot_controller.py`: `move_relative` 原子性（加 try/finally 确保 G90 恢复）
- [ ] `pipelines/calligraphy_pipeline.py`: 并发文件覆盖（使用 UUID 临时目录）
- [ ] `pipelines/calligraphy_pipeline.py`: 子进程超时控制
- [ ] `realWrite/src/robot_controller.py`: `_init_device()` 响应验证
- [ ] `backend/server.py`: 上传文件大小限制
- [ ] `pipelines/handwriting_pipeline.py`: 最大点数/笔画数限制
- [ ] `pipelines/text_pipeline.py`: 输入 Unicode 范围验证
- [ ] `core/robot_controller.py`: `execute_gcode()` 完成回调
- [ ] `frontend/js/app.js`: Canvas 增量重绘（非全量）

## 编写测试时的注意事项

1. **不能依赖真实硬件**：单元测试和集成测试应 mock `serial.Serial` 和 `RobotController`
2. **G-code 安全性**：任何测试生成的 G-code 在发送到真实机械臂前需人工审核（`G0` 快速移动可能碰撞）
3. **临时文件清理**：测试中创建的临时文件（`/tmp/*`, `outputs/*`, `uploads/*`）必须在 teardown 中清理
4. **conda 环境检测**：书法流水线测试需先检测 conda 环境是否存在，不存在则 skip
5. **异步测试**：FastAPI + WebSocket 测试需用 `pytest-asyncio` 或 `anyio`
