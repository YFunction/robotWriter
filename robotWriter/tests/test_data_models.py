"""
test_data_models.py — 数据模型单元测试

测试 Point / Stroke / LogEntry / PipelineResult 的:
- 创建与序列化
- 边缘情况 (空值、极值、类型错误)
- 往返转换一致性
"""

import math
import json
import pytest
from dataclasses import asdict

from core.data_models import Point, Stroke, LogEntry, PipelineResult


# ═══════════════════════════════════════════════════════
#  Point 测试
# ═══════════════════════════════════════════════════════

class TestPoint:
    """Point 数据模型测试"""

    def test_create_default(self):
        """默认值创建"""
        p = Point(x=0, y=0, pressure=0.5, timestamp=0.0)
        assert p.x == 0
        assert p.y == 0
        assert p.pressure == 0.5
        assert p.speed == 0.0
        assert p.x_tilt == 0.0
        assert p.y_tilt == 0.0
        assert p.rotation == 0.0

    def test_to_dict_roundtrip(self):
        """序列化往返一致性"""
        p = Point(x=100.5, y=200.3, pressure=0.75, timestamp=1.5,
                  speed=50.0, x_tilt=30.0, y_tilt=-15.0, rotation=45.0)
        d = p.to_dict()
        p2 = Point.from_dict(d)
        assert p2.x == p.x
        assert p2.y == p.y
        assert p2.pressure == p.pressure
        assert p2.timestamp == p.timestamp
        assert p2.speed == p.speed
        assert p2.x_tilt == p.x_tilt
        assert p2.y_tilt == p.y_tilt
        assert p2.rotation == p.rotation

    def test_from_dict_partial(self):
        """from_dict 缺少可选字段 — 使用默认值"""
        d = {"x": 10, "y": 20}
        p = Point.from_dict(d)
        assert p.x == 10
        assert p.y == 20
        assert p.pressure == 0.5  # 默认
        assert p.timestamp == 0.0
        assert p.speed == 0.0

    def test_extreme_values(self):
        """边界值: 零、负数、极大值"""
        # 零值
        p = Point(x=0, y=0, pressure=0, timestamp=0)
        assert p.pressure == 0

        # 负极值
        p = Point(x=-1e6, y=-1e6, pressure=-0.1, timestamp=-1)
        assert p.x == -1e6
        assert p.pressure == -0.1  # 压感可能为负 (未校验)

        # 极大值
        p = Point(x=1e10, y=1e10, pressure=1000, timestamp=1e10)
        assert p.x == 1e10

    def test_float_precision(self):
        """浮点精度"""
        p = Point(x=1.0 / 3.0, y=1.0 / 7.0, pressure=0.333333333, timestamp=0.000001)
        d = p.to_dict()
        p2 = Point.from_dict(d)
        assert abs(p2.x - p.x) < 1e-10

    def test_immutable_like_behavior(self):
        """Point 修改后不影响已保存的 dict"""
        p = Point(x=100, y=100, pressure=0.5, timestamp=0.0)
        d = p.to_dict()
        p.x = 999  # dataclass 可变
        assert d["x"] == 100  # dict 不受影响


# ═══════════════════════════════════════════════════════
#  Stroke 测试
# ═══════════════════════════════════════════════════════

class TestStroke:
    """Stroke 数据模型测试"""

    def test_create_empty(self):
        """空笔画"""
        s = Stroke()
        assert s.is_empty
        assert s.point_count == 0
        assert len(s.points) == 0

    def test_add_single_point(self):
        """添加单个点 — 速度应为 0"""
        s = Stroke()
        p = Point(x=100, y=100, pressure=0.5, timestamp=1.0)
        s.add_point(p)
        assert not s.is_empty
        assert s.point_count == 1
        assert s.points[0].speed == 0.0  # 单点无速度

    def test_add_multiple_points_speed(self):
        """多个点 — 自动计算速度"""
        s = Stroke()
        p0 = Point(x=0, y=0, pressure=0.5, timestamp=0.0)
        p1 = Point(x=3, y=4, pressure=0.5, timestamp=0.5)
        s.add_point(p0)
        s.add_point(p1)
        # 速度 = sqrt((3-0)^2 + (4-0)^2) / (0.5-0) = 5 / 0.5 = 10
        assert s.points[1].speed == pytest.approx(10.0)

    def test_add_point_zero_dt(self):
        """相邻点时间差为 0 — 不计算速度（保持默认 0）"""
        s = Stroke()
        p0 = Point(x=0, y=0, pressure=0.5, timestamp=1.0)
        p1 = Point(x=10, y=10, pressure=0.5, timestamp=1.0)  # 同一时间
        s.add_point(p0)
        s.add_point(p1)
        assert s.points[1].speed == pytest.approx(0.0)

    def test_to_dict_roundtrip(self):
        """序列化往返"""
        s = Stroke(color="#ff0000", pen_width=3.0)
        s.add_point(Point(x=0, y=0, pressure=0.3, timestamp=0.0))
        s.add_point(Point(x=10, y=10, pressure=0.7, timestamp=0.1))
        d = s.to_dict()
        s2 = Stroke.from_dict(d)
        assert s2.color == s.color
        assert s2.pen_width == s.pen_width
        assert s2.point_count == s.point_count
        for p1, p2 in zip(s.points, s2.points):
            assert p1.x == p2.x
            assert p1.pressure == p2.pressure

    def test_from_dict_empty_list(self):
        """空字典的 points 列表"""
        d = {"points": [], "color": "#000", "pen_width": 1.0}
        s = Stroke.from_dict(d)
        assert s.is_empty

    def test_from_dict_missing_fields(self):
        """缺少可选字段 — 使用默认值"""
        d = {"points": [{"x": 1, "y": 2}]}
        s = Stroke.from_dict(d)
        assert s.color == "#000000"  # 默认
        assert s.pen_width == 2.0

    def test_many_points(self):
        """大数据量: 10000 个点"""
        s = Stroke()
        for i in range(10000):
            p = Point(x=float(i), y=float(i), pressure=0.5, timestamp=float(i) * 0.001)
            s.add_point(p)
        assert s.point_count == 10000

    def test_negative_timestamp(self):
        """负时间戳 — 速度计算行为"""
        s = Stroke()
        p0 = Point(x=0, y=0, pressure=0.5, timestamp=-0.5)
        p1 = Point(x=10, y=0, pressure=0.5, timestamp=-0.3)
        s.add_point(p0)
        s.add_point(p1)
        # dt = -0.3 - (-0.5) = 0.2, speed = 10 / 0.2 = 50
        assert s.points[1].speed == pytest.approx(50.0)


# ═══════════════════════════════════════════════════════
#  LogEntry 测试
# ═══════════════════════════════════════════════════════

class TestLogEntry:
    """LogEntry 数据模型测试"""

    def test_create_basic(self):
        entry = LogEntry(timestamp=1.0, level="INFO", message="test")
        assert entry.timestamp == 1.0
        assert entry.level == "INFO"
        assert entry.message == "test"
        assert entry.detail == ""

    def test_create_with_detail(self):
        entry = LogEntry(timestamp=2.0, level="ERROR", message="fail", detail="stack trace")
        assert entry.detail == "stack trace"

    def test_all_log_levels(self):
        """所有日志级别"""
        for level in ["INFO", "SEND", "RECV", "ERROR", "WARN"]:
            entry = LogEntry(timestamp=0, level=level, message="x")
            d = entry.to_dict()
            assert d["level"] == level

    def test_unicode_message(self):
        """中文消息"""
        entry = LogEntry(timestamp=0, level="INFO", message="机械臂连接成功 🎉")
        d = entry.to_dict()
        assert "机械臂" in d["message"]


# ═══════════════════════════════════════════════════════
#  PipelineResult 测试
# ═══════════════════════════════════════════════════════

class TestPipelineResult:
    """PipelineResult 数据模型测试"""

    def test_success_defaults(self):
        result = PipelineResult(success=True)
        assert result.success
        assert result.message == ""
        assert result.gcode == ""
        assert result.error is None

    def test_failure_with_error(self):
        result = PipelineResult(success=False, message="处理失败", error="ValueError: empty input")
        assert not result.success
        assert "失败" in result.message
        assert result.error is not None

    def test_to_dict(self):
        result = PipelineResult(success=True, message="完成", gcode="G21\nG90\n")
        d = result.to_dict()
        assert d["success"] is True
        assert "G21" in d["gcode"]

    def test_with_preview(self):
        result = PipelineResult(success=True, preview_image=b"fake_image_bytes")
        assert result.preview_image == b"fake_image_bytes"

    def test_intermediate_images(self):
        result = PipelineResult(success=True)
        result.intermediate_images["step1"] = b"img1"
        result.intermediate_images["step2"] = b"img2"
        assert len(result.intermediate_images) == 2
