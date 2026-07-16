"""
handwriting_pipeline.py — 手写板实时采集 → G-code 流水线

封装 realWrite 项目的实时手写处理：
- 接收来自 WebSocket 的实时笔迹数据
- 累积笔画并生成 G-code
- 支持实时流式传输到机械臂
"""

import time
import threading
from typing import List, Optional, Callable

from core.data_models import Point, Stroke
from core.gcode_utils import GCodeGenerator
from core.robot_controller import RobotController
from core.config import get_config


class HandwritingPipeline:
    """手写板实时处理流水线

    管理画布状态、笔画累积、G-code 生成和机械臂流式传输。
    """

    def __init__(self, canvas_width: int = 800, canvas_height: int = 800):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        # 笔画存储
        self.strokes: List[Stroke] = []
        self.current_stroke: Optional[Stroke] = None

        # G-code 生成器
        self.gcode_gen = GCodeGenerator()

        # 机器人控制器引用
        self.robot: Optional[RobotController] = None

        # 流式传输开关
        self.streaming_enabled = False

        # 回调
        self._stroke_callbacks: List[Callable] = []
        self._gcode_callbacks: List[Callable] = []

        # 线程安全锁
        self._lock = threading.Lock()

    # ═══════════════════════════════════════════════════════
    #  笔画管理
    # ═══════════════════════════════════════════════════════

    def on_pointer_down(self, x: float, y: float, pressure: float = 0.5,
                         x_tilt: float = 0, y_tilt: float = 0,
                         rotation: float = 0):
        """笔按下事件"""
        with self._lock:
            self.current_stroke = Stroke()
            point = Point(
                x=x, y=y,
                pressure=pressure,
                timestamp=time.time(),
                x_tilt=x_tilt,
                y_tilt=y_tilt,
                rotation=rotation,
            )
            self.current_stroke.add_point(point)

            should_stream = self.streaming_enabled and self.robot

        # 锁外：流式下笔
        if should_stream:
            self._stream_point(point, is_down=True)

    def on_pointer_move(self, x: float, y: float, pressure: float = 0.5,
                         x_tilt: float = 0, y_tilt: float = 0,
                         rotation: float = 0):
        """笔移动事件"""
        with self._lock:
            if self.current_stroke is None:
                return

            point = Point(
                x=x, y=y,
                pressure=pressure,
                timestamp=time.time(),
                x_tilt=x_tilt,
                y_tilt=y_tilt,
                rotation=rotation,
            )
            self.current_stroke.add_point(point)

            # 延迟流式传输：避免锁内发机器人指令
            should_stream = self.streaming_enabled and self.robot
            stroke = self.current_stroke  # 引用，锁外使用

        # 锁外：通知笔画更新 + 流式传输
        for cb in self._stroke_callbacks:
            try:
                cb(stroke)
            except Exception:
                pass

        if should_stream:
            self._stream_point(point, is_down=False)

    def on_pointer_up(self, x: float, y: float, pressure: float = 0.5,
                       x_tilt: float = 0, y_tilt: float = 0,
                       rotation: float = 0):
        """笔抬起事件"""
        with self._lock:
            if self.current_stroke is None:
                return

            point = Point(
                x=x, y=y,
                pressure=pressure,
                timestamp=time.time(),
                x_tilt=x_tilt,
                y_tilt=y_tilt,
                rotation=rotation,
            )
            self.current_stroke.add_point(point)

            if not self.current_stroke.is_empty:
                self.strokes.append(self.current_stroke)

            should_stream = self.streaming_enabled and self.robot
            self.current_stroke = None

        # 锁外：流式抬刀
        if should_stream:
            self._stream_lift()

        # 锁外：延迟生成 GCode（避免锁内阻塞后续事件）
        gcode = self.generate_gcode()
        for cb in self._gcode_callbacks:
            try:
                cb(gcode)
            except Exception:
                pass

    # ═══════════════════════════════════════════════════════
    #  流式传输
    # ═══════════════════════════════════════════════════════

    def _stream_point(self, point: Point, is_down: bool = False):
        """将点流式发送到机械臂"""
        if not self.robot or not self.robot.is_connected:
            return

        x_mm, y_mm = self.gcode_gen._canvas_to_mm(
            point.x, point.y, self.canvas_width, self.canvas_height
        )
        z = self.gcode_gen._pressure_to_z(point.pressure) + self.gcode_gen.work_height

        if is_down:
            self.robot.send_command(
                f"G0 X{x_mm:.3f} Y{y_mm:.3f} F{self.gcode_gen.travel_feed}"
            )
            self.robot.send_command(
                f"G1 Z{z:.3f} F{self.gcode_gen.feed_rate}"
            )
        else:
            f = self.gcode_gen._speed_to_feedrate(point.speed)
            self.robot.send_command(
                f"G1 X{x_mm:.3f} Y{y_mm:.3f} Z{z:.3f} F{f}"
            )

    def _stream_lift(self):
        """抬刀"""
        if self.robot and self.robot.is_connected:
            self.robot.send_command(
                f"G0 Z{self.gcode_gen.safe_z:.2f} F{self.gcode_gen.travel_feed}"
            )

    # ═══════════════════════════════════════════════════════
    #  G-code 操作
    # ═══════════════════════════════════════════════════════

    def generate_gcode(self) -> str:
        """从所有笔画生成 G-code"""
        with self._lock:
            all_strokes = list(self.strokes)
            if self.current_stroke and not self.current_stroke.is_empty:
                all_strokes.append(self.current_stroke)

        return self.gcode_gen.generate_from_strokes(
            all_strokes, self.canvas_width, self.canvas_height
        )

    def get_gcode_for_stroke(self, stroke: Stroke) -> str:
        """为单个笔画生成 G-code"""
        return self.gcode_gen.generate_stroke_gcode(
            stroke.points, self.canvas_width, self.canvas_height
        )

    # ═══════════════════════════════════════════════════════
    #  画布操作
    # ═══════════════════════════════════════════════════════

    def clear(self):
        """清空画布"""
        with self._lock:
            self.strokes.clear()
            self.current_stroke = None

    def undo(self):
        """撤销最后一个笔画"""
        with self._lock:
            if self.strokes:
                self.strokes.pop()

    def get_state(self) -> dict:
        """获取当前状态"""
        with self._lock:
            return {
                "strokes": [s.to_dict() for s in self.strokes],
                "current_stroke": self.current_stroke.to_dict() if self.current_stroke else None,
                "canvas_width": self.canvas_width,
                "canvas_height": self.canvas_height,
                "streaming_enabled": self.streaming_enabled,
                "stroke_count": len(self.strokes),
            }

    def load_strokes(self, strokes_data: list):
        """从数据加载笔画"""
        with self._lock:
            self.strokes = [Stroke.from_dict(s) for s in strokes_data]

    # ═══════════════════════════════════════════════════════
    #  回调
    # ═══════════════════════════════════════════════════════

    def on_stroke_update(self, callback: Callable):
        """注册笔画更新回调"""
        self._stroke_callbacks.append(callback)

    def on_gcode_update(self, callback: Callable):
        """注册 G-code 更新回调"""
        self._gcode_callbacks.append(callback)
