"""
data_models.py — 统一数据模型

整合 realWrite 的 Point/Stroke 和 robot_controller 的 LogEntry。
所有模块共享这些基础数据结构。
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class Point:
    """单个采样点，包含手写笔的所有采集信息"""
    x: float               # 画布坐标 X (像素)
    y: float               # 画布坐标 Y (像素)
    pressure: float        # 压感 0.0 ~ 1.0
    timestamp: float       # 时间戳 (秒)
    speed: float = 0.0     # 瞬时速度 (像素/秒)，由相邻点计算
    x_tilt: float = 0.0    # X轴倾斜角 (-60° ~ +60°)
    y_tilt: float = 0.0    # Y轴倾斜角 (-60° ~ +60°)
    rotation: float = 0.0  # 笔旋转角 (度)

    def to_dict(self) -> dict:
        return {
            "x": self.x, "y": self.y,
            "pressure": self.pressure,
            "timestamp": self.timestamp,
            "speed": self.speed,
            "x_tilt": self.x_tilt,
            "y_tilt": self.y_tilt,
            "rotation": self.rotation,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Point":
        return cls(
            x=d["x"], y=d["y"],
            pressure=d.get("pressure", 0.5),
            timestamp=d.get("timestamp", 0.0),
            speed=d.get("speed", 0.0),
            x_tilt=d.get("x_tilt", 0.0),
            y_tilt=d.get("y_tilt", 0.0),
            rotation=d.get("rotation", 0.0),
        )


@dataclass
class Stroke:
    """单次笔画，包含一系列采样点"""
    points: List[Point] = field(default_factory=list)
    color: str = "#000000"
    pen_width: float = 2.0

    def add_point(self, point: Point):
        """添加采样点，自动计算速度"""
        if self.points:
            prev = self.points[-1]
            dt = point.timestamp - prev.timestamp
            if dt > 0:
                dx = point.x - prev.x
                dy = point.y - prev.y
                point.speed = math.sqrt(dx * dx + dy * dy) / dt
        self.points.append(point)

    def to_dict(self) -> dict:
        return {
            "points": [p.to_dict() for p in self.points],
            "color": self.color,
            "pen_width": self.pen_width,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stroke":
        stroke = cls(
            color=d.get("color", "#000000"),
            pen_width=d.get("pen_width", 2.0),
        )
        for pd in d.get("points", []):
            stroke.points.append(Point.from_dict(pd))
        return stroke

    @property
    def point_count(self) -> int:
        return len(self.points)

    @property
    def is_empty(self) -> bool:
        return len(self.points) == 0


@dataclass
class LogEntry:
    """机器人日志条目"""
    timestamp: float
    level: str  # INFO, SEND, RECV, ERROR, WARN
    message: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass
class PipelineResult:
    """流水线执行结果"""
    success: bool
    message: str = ""
    gcode: str = ""
    preview_image: Optional[bytes] = None  # base64 或原始字节
    intermediate_images: Dict[str, bytes] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        import base64
        result = {
            "success": self.success,
            "message": self.message,
            "gcode": self.gcode,
            "preview_image": None,
            "intermediate_images": {},
            "error": self.error,
        }
        if self.preview_image:
            result["preview_image"] = base64.b64encode(self.preview_image).decode('utf-8')
        for key, img in self.intermediate_images.items():
            result["intermediate_images"][key] = base64.b64encode(img).decode('utf-8')
        return result
