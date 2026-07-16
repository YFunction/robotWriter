#!/usr/bin/env python3
"""
run.py — robotWriter 统一启动入口

启动统一服务器，整合三大功能：
- 人脸素描 → G-code
- 书法轨迹 → G-code
- 手写板 → 实时机械臂
"""

import sys
import os

# 确保 robotWriter 包可导入
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from backend.server import main

if __name__ == "__main__":
    main()
