"""
gcode_utils.py — 统一 G-code 生成和解析工具

提供 GCodeGenerator（手写→G-code）和 GCodeParser（G-code→2D预览坐标）。
"""

import math
from typing import List, Tuple, Optional
from datetime import datetime


class GCodeGenerator:
    """G-code 生成引擎

    将二维坐标和压感数据转换为三维 G-code。
    - XY: 绘图坐标映射到真实尺寸
    - Z: 压感在 [surface_z, max_depth] 区间线性映射
    - F: 进给速率由速度控制
    """

    # 默认参数
    DEFAULT_SCALE = 1.0
    DEFAULT_ORIGIN_X = 0.0
    DEFAULT_ORIGIN_Y = 0.0
    DEFAULT_SAFE_Z = 5.0
    DEFAULT_SURFACE_Z = 0.0
    DEFAULT_MAX_DEPTH = -2.0
    DEFAULT_FEED_RATE = 1000
    DEFAULT_TRAVEL_FEED = 3000
    DEFAULT_WORK_HEIGHT = 0.0
    BASE_SIZE_MM = 100.0

    def __init__(self):
        self.scale = self.DEFAULT_SCALE
        self.origin_x = self.DEFAULT_ORIGIN_X
        self.origin_y = self.DEFAULT_ORIGIN_Y
        self.safe_z = self.DEFAULT_SAFE_Z
        self.surface_z = self.DEFAULT_SURFACE_Z
        self.max_depth = self.DEFAULT_MAX_DEPTH
        self.feed_rate = self.DEFAULT_FEED_RATE
        self.travel_feed = self.DEFAULT_TRAVEL_FEED
        self.work_height = self.DEFAULT_WORK_HEIGHT

    def _canvas_to_mm(self, x: float, y: float,
                      canvas_w: int, canvas_h: int) -> Tuple[float, float]:
        """画布像素坐标 → 毫米坐标（左下角原点，Y 轴向上）"""
        mm_x = (x / canvas_w) * self.BASE_SIZE_MM * self.scale
        mm_y = ((canvas_h - y) / canvas_h) * self.BASE_SIZE_MM * self.scale
        return mm_x + self.origin_x, mm_y + self.origin_y

    def _pressure_to_z(self, pressure: float) -> float:
        """压感 → Z 深度（线性映射）"""
        depth_range = self.max_depth - self.surface_z
        return self.surface_z + pressure * depth_range

    def _speed_to_feedrate(self, speed: float) -> int:
        """速度 → 进给速率（带上下限）"""
        if speed <= 0:
            return self.feed_rate
        rate = int(speed * 60 * self.scale)
        return max(200, min(5000, rate))

    def generate_header(self, canvas_w: int, canvas_h: int) -> str:
        """生成 G-code 头部"""
        return f"""; ========================================
; robotWriter G-code
; 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
; 画布尺寸: {canvas_w}×{canvas_h} px
; 缩放比例: {self.scale}
; 安全高度: {self.safe_z} mm
; 雕刻深度: {self.surface_z} ~ {self.max_depth} mm
; ========================================
G21 ; 毫米单位
G90 ; 绝对定位
G17 ; XY 平面
G0 Z{self.safe_z:.2f} F{self.travel_feed}
"""

    def generate_footer(self) -> str:
        """生成 G-code 尾部"""
        return f"""
; --- 完成 ---
G0 Z{self.safe_z:.2f} F{self.travel_feed}
G0 X0 Y0 F{self.travel_feed}
"""

    def generate_stroke_gcode(self, points: list, canvas_w: int, canvas_h: int) -> str:
        """将笔画点列表转为 G-code 段"""
        if not points:
            return ""

        lines = []
        # 起始点 — 移动到位置并下刀
        p0 = points[0]
        x0, y0 = self._canvas_to_mm(p0.x, p0.y, canvas_w, canvas_h)
        z0 = self._pressure_to_z(p0.pressure) + self.work_height
        lines.append(f"G0 X{x0:.3f} Y{y0:.3f} F{self.travel_feed}")
        lines.append(f"G1 Z{z0:.3f} F{self.feed_rate}")

        # 后续点
        for i in range(1, len(points)):
            p = points[i]
            x, y = self._canvas_to_mm(p.x, p.y, canvas_w, canvas_h)
            z = self._pressure_to_z(p.pressure) + self.work_height
            f = self._speed_to_feedrate(p.speed)

            # 只在变化时输出
            if i == 1:
                lines.append(f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} F{f}")
            else:
                lines.append(f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} F{f}")

        # 抬刀
        lines.append(f"G0 Z{self.safe_z:.2f} F{self.travel_feed}")
        return '\n'.join(lines)

    def generate_from_strokes(self, strokes: list, canvas_w: int = 800,
                               canvas_h: int = 800) -> str:
        """从笔画列表生成完整 G-code"""
        parts = [self.generate_header(canvas_w, canvas_h)]
        for stroke in strokes:
            if hasattr(stroke, 'points'):
                points = stroke.points
            else:
                points = stroke
            if points:
                parts.append(self.generate_stroke_gcode(points, canvas_w, canvas_h))
        parts.append(self.generate_footer())
        return '\n'.join(parts)

    def generate_from_xy_arrays(self, xy_arrays: list, pressures: list = None,
                                 canvas_w: int = 800, canvas_h: int = 800) -> str:
        """从坐标数组列表生成 G-code（用于 write 流水线输出）"""
        parts = [self.generate_header(canvas_w, canvas_h)]

        for i, arr in enumerate(xy_arrays):
            if len(arr) == 0:
                continue
            lines = []
            for j, pt in enumerate(arr):
                px, py = pt[0], pt[1]
                x, y = self._canvas_to_mm(px, py, canvas_w, canvas_h)
                pr = pressures[i][j] if pressures and i < len(pressures) and j < len(pressures[i]) else 0.5
                z = self._pressure_to_z(pr) + self.work_height

                if j == 0:
                    lines.append(f"G0 X{x:.3f} Y{y:.3f} F{self.travel_feed}")
                    lines.append(f"G1 Z{z:.3f} F{self.feed_rate}")
                else:
                    lines.append(f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} F{self.feed_rate}")

            lines.append(f"G0 Z{self.safe_z:.2f} F{self.travel_feed}")
            parts.append('\n'.join(lines))

        parts.append(self.generate_footer())
        return '\n'.join(parts)


class GCodeParser:
    """G-code 解析器 — 将 G-code 文本解析为 2D 预览坐标段"""

    @staticmethod
    def parse_gcode(gcode_text: str) -> dict:
        """
        解析 G-code 文本，提取 XY 坐标用于 2D 预览。

        返回:
            {
                "segments": [  # 每个 segment 是一段连续绘制
                    {"points": [[x1,y1], [x2,y2], ...], "type": "draw"},
                    ...
                ],
                "bounds": {"min_x": ..., "max_x": ..., "min_y": ..., "max_y": ...},
                "total_points": int,
            }
        """
        segments = []
        current_segment = []
        current_type = "travel"  # travel = 空行程, draw = 绘制

        x, y = 0.0, 0.0
        min_x = min_y = float('inf')
        max_x = max_y = float('-inf')

        for line in gcode_text.split('\n'):
            line = line.strip()
            if not line or line.startswith(';') or line.startswith('('):
                continue

            # 解析 G-code 指令
            upper = line.upper()
            parts = line.split()

            # 提取坐标
            new_x, new_z = None, None  # new_z 用于判断是否下刀

            for part in parts:
                if part[0].upper() == 'X':
                    try:
                        new_x = float(part[1:])
                        min_x = min(min_x, new_x)
                        max_x = max(max_x, new_x)
                    except ValueError:
                        pass
                elif part[0].upper() == 'Y':
                    try:
                        new_y = float(part[1:])
                        min_y = min(min_y, new_y)
                        max_y = max(max_y, new_y)
                    except ValueError:
                        pass
                elif part[0].upper() == 'Z':
                    try:
                        new_z = float(part[1:])
                    except ValueError:
                        pass

            cmd = parts[0].upper() if parts else ""

            if cmd in ('G0', 'G00'):
                # 快速移动（空行程）— 如果之前有绘制段，保存它
                if current_segment:
                    segments.append({"points": current_segment, "type": current_type})
                    current_segment = []
                current_type = "travel"

                if new_x is not None and new_y is not None:
                    # 空行程的 Z 抬刀点，记录坐标用于移动到下一个笔画起点
                    x, y = new_x, new_y
                    if new_z is not None:
                        # Z 抬刀不形成绘制
                        pass

            elif cmd in ('G1', 'G01'):
                # 线性移动（可能是绘制）
                if new_x is not None and new_y is not None:
                    x, y = new_x, new_y

                    # 判断：Z 值低于安全高度 = 绘制
                    if new_z is not None and new_z < 0:
                        current_type = "draw"

                    if current_type == "draw" or (new_z is not None):
                        current_segment.append([x, y])

            elif cmd == 'G21' or cmd == 'G90' or cmd == 'G91' or cmd == 'G17':
                continue  # 设置指令，跳过
            elif cmd.startswith('M') or cmd.startswith('G92'):
                continue  # 辅助指令

        # 保存最后一个段
        if current_segment:
            segments.append({"points": current_segment, "type": current_type})

        # 计算边界
        if min_x == float('inf'):
            min_x, max_x, min_y, max_y = 0, 100, 0, 100

        total_points = sum(len(s["points"]) for s in segments)

        return {
            "segments": segments,
            "bounds": {
                "min_x": min_x, "max_x": max_x,
                "min_y": min_y, "max_y": max_y,
            },
            "total_points": total_points,
        }

    @staticmethod
    def gcode_bounds(gcode_text: str) -> dict:
        """快速获取 G-code 的边界框"""
        parsed = GCodeParser.parse_gcode(gcode_text)
        return parsed["bounds"]
