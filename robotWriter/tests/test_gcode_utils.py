"""
test_gcode_utils.py — G-code 生成和解析测试

测试 GCodeGenerator 和 GCodeParser:
- 坐标映射和压感深度转换
- G-code 头部/尾部格式
- 边缘情况 (空笔画、单点、极限值)
"""

import re
import math
import pytest

from core.gcode_utils import GCodeGenerator
from core.data_models import Point, Stroke


# ═══════════════════════════════════════════════════════
#  GCodeGenerator 测试
# ═══════════════════════════════════════════════════════

class TestGCodeGenerator:
    """G-code 生成器测试"""

    # ── 初始化和参数 ──

    def test_default_init(self, gcode_gen):
        """默认初始化参数"""
        assert gcode_gen.scale == 1.0
        assert gcode_gen.safe_z == 5.0
        assert gcode_gen.surface_z == 0.0
        assert gcode_gen.max_depth == -2.0
        assert gcode_gen.feed_rate == 1000
        assert gcode_gen.work_height == 0.0

    def test_parameter_override(self):
        """参数可被外部覆盖"""
        gen = GCodeGenerator()
        gen.scale = 2.0
        gen.safe_z = 10.0
        gen.work_height = -1.5
        assert gen.scale == 2.0
        assert gen.safe_z == 10.0
        assert gen.work_height == -1.5

    # ── 坐标映射 ──

    def test_canvas_to_mm_origin(self, gcode_gen):
        """原点坐标映射 (0,0) → 左下角 (origin_x, origin_y + base_size)"""
        gcode_gen.scale = 1.0
        gcode_gen.origin_x = 0.0
        gcode_gen.origin_y = 0.0
        mx, my = gcode_gen._canvas_to_mm(0, 0, 800, 800)
        # x: 0/800 * 100 * 1 = 0
        assert mx == pytest.approx(0.0)
        # y: (800-0)/800 * 100 * 1 = 100
        assert my == pytest.approx(100.0)

    def test_canvas_to_mm_corner(self, gcode_gen):
        """右下角映射"""
        gcode_gen.scale = 1.0
        gcode_gen.origin_x = 10.0
        gcode_gen.origin_y = 20.0
        mx, my = gcode_gen._canvas_to_mm(800, 800, 800, 800)
        assert mx == pytest.approx(100.0 + 10.0)  # base + origin_x
        assert my == pytest.approx(0.0 + 20.0)    # top → 0 + origin_y

    def test_canvas_to_mm_with_scale(self, gcode_gen):
        """缩放比影响映射"""
        gcode_gen.scale = 0.5
        mx, my = gcode_gen._canvas_to_mm(400, 400, 800, 800)
        # x: 400/800 * 100 * 0.5 = 25
        assert mx == pytest.approx(25.0)
        # y: (800-400)/800 * 100 * 0.5 = 25
        assert my == pytest.approx(25.0)

    def test_canvas_to_mm_zero_canvas(self, gcode_gen):
        """零尺寸画布 — 除零错误防护"""
        with pytest.raises(ZeroDivisionError):
            gcode_gen._canvas_to_mm(0, 0, 0, 0)

    def test_canvas_to_mm_negative_coords(self, gcode_gen):
        """负数坐标"""
        mx, my = gcode_gen._canvas_to_mm(-100, -100, 800, 800)
        assert mx < 0  # x 可以为负
        assert my > 100  # y 反转后超过 100

    # ── 压感 → Z 深度 ──

    def test_pressure_to_z_min(self, gcode_gen):
        """最小压感 → surface_z"""
        z = gcode_gen._pressure_to_z(0.0)
        assert z == pytest.approx(gcode_gen.surface_z)

    def test_pressure_to_z_max(self, gcode_gen):
        """最大压感 → max_depth"""
        z = gcode_gen._pressure_to_z(1.0)
        assert z == pytest.approx(gcode_gen.max_depth)

    def test_pressure_to_z_mid(self, gcode_gen):
        """中等压感"""
        z = gcode_gen._pressure_to_z(0.5)
        assert z == pytest.approx((gcode_gen.surface_z + gcode_gen.max_depth) / 2)

    def test_pressure_out_of_range(self, gcode_gen):
        """压感超出 [0,1] — 不做 clamp，直接映射"""
        z_below = gcode_gen._pressure_to_z(-0.5)
        z_above = gcode_gen._pressure_to_z(1.5)
        # 负压感映射到 surface_z 上方 (surface_z + (-0.5)*(max_depth - surface_z))
        # = 0 + (-0.5)*(-2) = 1.0 > surface_z
        assert z_below > gcode_gen.surface_z  # > 0 (surface is 0)
        # 高压感映射到 max_depth 下方
        # = 0 + 1.5*(-2) = -3 < max_depth(-2)
        assert z_above < gcode_gen.max_depth  # < -2 (max_depth is -2)

    # ── 速度 → 进给速率 ──

    def test_speed_to_feedrate_zero(self, gcode_gen):
        """速度0 → 默认进给"""
        f = gcode_gen._speed_to_feedrate(0)
        assert f == gcode_gen.feed_rate

    def test_speed_to_feedrate_negative(self, gcode_gen):
        """负速度 → 默认进给"""
        f = gcode_gen._speed_to_feedrate(-50)
        assert f == gcode_gen.feed_rate

    def test_speed_to_feedrate_clamping(self, gcode_gen):
        """速率下限 200, 上限 5000"""
        f_low = gcode_gen._speed_to_feedrate(1)
        assert f_low >= 200
        f_high = gcode_gen._speed_to_feedrate(10000)
        assert f_high <= 5000

    def test_speed_to_feedrate_with_scale(self, gcode_gen):
        """缩放影响进给"""
        gcode_gen.scale = 2.0
        f = gcode_gen._speed_to_feedrate(10)  # 10 * 60 * 2 = 1200
        assert f == 1200

    # ── 头部/尾部格式 ──

    def test_generate_header(self, gcode_gen):
        """头部包含关键指令"""
        header = gcode_gen.generate_header(800, 600)
        assert "G21" in header        # 毫米单位
        assert "G90" in header        # 绝对定位
        assert "G17" in header        # XY 平面
        assert "G0 Z" in header
        assert f"Z{gcode_gen.safe_z:.2f}" in header

    def test_generate_footer(self, gcode_gen):
        """尾部包含回零"""
        footer = gcode_gen.generate_footer()
        assert "G0 Z" in footer
        assert "G0 X0 Y0" in footer

    # ── 笔画生成 ──

    def test_generate_empty_stroke(self, gcode_gen):
        """空笔画列表 → 空字符串"""
        result = gcode_gen.generate_stroke_gcode([], 800, 800)
        assert result == ""

    def test_generate_single_point_stroke(self, gcode_gen):
        """单点笔画"""
        p = Point(x=100, y=100, pressure=0.5, timestamp=0)
        result = gcode_gen.generate_stroke_gcode([p], 800, 800)
        # 应该有: 移动到点, 下刀, 抬刀
        assert "G0 X" in result     # 移动
        assert "G1 Z" in result     # 下刀
        assert "G0 Z" in result     # 抬刀
        lines = result.strip().split('\n')
        assert len(lines) >= 3

    def test_generate_multi_point_stroke(self, gcode_gen, sample_points):
        """多点笔画 — 逐点 G1"""
        result = gcode_gen.generate_stroke_gcode(sample_points, 800, 800)
        lines = result.strip().split('\n')
        # 至少 1 move + 1 plunge + 4 G1 moves + 1 retract
        assert len(lines) >= 7
        assert "G1 X" in result
        assert 'G1' in result

    def test_generate_stroke_contains_feedrate(self, gcode_gen, sample_points):
        """G-code 包含 F 进给速率"""
        result = gcode_gen.generate_stroke_gcode(sample_points, 800, 800)
        assert "F" in result

    def test_generate_stroke_work_height_offset(self, gcode_gen, sample_points):
        """工作高度偏移影响 Z"""
        gcode_gen.work_height = 2.0
        result = gcode_gen.generate_stroke_gcode(sample_points, 800, 800)
        # Z 应该包含偏移
        assert re.search(r'Z\d+\.\d+', result)

    # ── 完整 G-code 生成 ──

    def test_generate_from_strokes(self, gcode_gen, sample_strokes):
        """多笔画完整 G-code"""
        result = gcode_gen.generate_from_strokes(sample_strokes, 800, 800)
        assert "G21" in result
        assert "G90" in result
        assert "G0 Z" in result    # 安全高度
        assert "G0 X0 Y0" in result  # 回零

    def test_generate_from_strokes_empty(self, gcode_gen):
        """空笔画列表"""
        result = gcode_gen.generate_from_strokes([], 800, 800)
        assert "G21" in result  # 头部仍然生成
        assert "G0 X0 Y0" in result  # 尾部

    def test_generate_from_strokes_with_dicts(self, gcode_gen):
        """传入 dict 列表（非 Stroke 对象）— 应安全处理"""
        # hasattr 检查失效时, points = stroke (dict), 用空 dict 跳过 if points
        result = gcode_gen.generate_from_strokes([{}], 800, 800)
        assert "G21" in result  # 头部生成
        # 确保没有 G0 X... Y... (笔画移动指令只存在于头部/尾部之外)
        assert "G0 X0 Y0" in result  # 尾部回零存在

    def test_generate_from_xy_arrays(self, gcode_gen):
        """从坐标数组列表生成"""
        arrays = [[(100, 200), (110, 210), (120, 220)]]
        pressures = [[0.3, 0.5, 0.7]]
        result = gcode_gen.generate_from_xy_arrays(arrays, pressures, 800, 800)
        assert "G0 X" in result
        assert "G1 Z" in result

    def test_generate_from_xy_arrays_empty(self, gcode_gen):
        """空坐标数组"""
        arrays = [[]]
        result = gcode_gen.generate_from_xy_arrays(arrays, None, 800, 800)
        assert "G21" in result  # 头部
        assert "G0 X0 Y0" in result  # 尾部

    def test_generate_from_xy_arrays_no_pressure(self, gcode_gen):
        """无压感数据 — 使用默认 0.5"""
        arrays = [[(100, 200)]]
        result = gcode_gen.generate_from_xy_arrays(arrays, None, 800, 800)
        assert "Z" in result

    # ── 边缘情况 ──

    def test_very_large_canvas(self, gcode_gen):
        """超大画布"""
        p = Point(x=1e6, y=1e6, pressure=0.5, timestamp=0)
        result = gcode_gen.generate_stroke_gcode([p], 1000000, 1000000)
        assert len(result) > 0

    def test_extreme_scale(self, gcode_gen):
        """极端缩放比"""
        gcode_gen.scale = 0.001
        p = Point(x=400, y=400, pressure=0.5, timestamp=0)
        result = gcode_gen.generate_stroke_gcode([p], 800, 800)
        assert len(result) > 0

        gcode_gen.scale = 1000.0
        result = gcode_gen.generate_stroke_gcode([p], 800, 800)
        assert len(result) > 0

    def test_gcode_syntax_validity(self, gcode_gen, sample_strokes):
        """生成的 G-code 不包含空行中的纯换行"""
        result = gcode_gen.generate_from_strokes(sample_strokes, 800, 800)
        for line in result.strip().split('\n'):
            if line.strip():
                # 有效的 G-code 行以 G/M/; 开头
                assert line.strip()[0] in ('G', 'M', ';'), f"Invalid G-code line: {line}"
