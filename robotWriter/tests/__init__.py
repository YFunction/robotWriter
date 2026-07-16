"""
tests/__init__.py — robotWriter 测试套件

覆盖范围:
- 核心模块: config, data_models, gcode_utils, robot_controller
- 流水线: face, text, calligraphy, handwriting
- API 端点: FastAPI TestClient + WebSocket
- 压力/边缘: 并发、边界条件、异常路径
"""

import sys
import os

# 确保 robotWriter 包可导入
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)
