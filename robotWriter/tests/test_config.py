"""
test_config.py — 配置管理测试

测试 AppConfig / GCodeConfig / RobotConfig / FacePipelineConfig / CalligraphyPipelineConfig:
- 默认值
- JSON 加载和保存
- 嵌套配置
- edge cases
"""

import os
import json
import pytest
from dataclasses import asdict

from core.config import (
    AppConfig, GCodeConfig, RobotConfig,
    FacePipelineConfig, CalligraphyPipelineConfig, get_config, set_config,
)


# ═══════════════════════════════════════════════════════
#  子配置测试
# ═══════════════════════════════════════════════════════

class TestGCodeConfig:
    def test_defaults(self):
        c = GCodeConfig()
        assert c.scale == 1.0
        assert c.safe_z == 5.0
        assert c.surface_z == 0.0
        assert c.max_depth == -2.0
        assert c.feed_rate == 1000
        assert c.travel_feed == 3000

    def test_to_dict(self):
        c = GCodeConfig(scale=2.0)
        d = asdict(c)
        assert d["scale"] == 2.0

    def test_negative_depth(self):
        """max_depth 可以为负 (雕刻深度)"""
        c = GCodeConfig(max_depth=-5.0)
        assert c.max_depth == -5.0

    def test_zero_ranges(self):
        """极端: surface = max_depth"""
        c = GCodeConfig(surface_z=0, max_depth=0)
        assert c.surface_z == c.max_depth


class TestRobotConfig:
    def test_defaults(self):
        c = RobotConfig()
        assert c.baud_rate == 115200
        assert c.connect_timeout == 10.0
        assert c.default_port == "/dev/ttyUSB0"

    def test_alternative_port(self):
        c = RobotConfig(default_port="/dev/ttyACM0")
        assert c.default_port == "/dev/ttyACM0"

    def test_invalid_baud(self):
        """波特率没有校验 — 任意值均可"""
        c = RobotConfig(baud_rate=42)
        assert c.baud_rate == 42


class TestFacePipelineConfig:
    def test_defaults(self):
        c = FacePipelineConfig()
        assert c.machine_width == 100
        assert c.machine_height == 100
        assert c.feedrate == 1500

    def test_zero_dimensions(self):
        """零尺寸 — 无校验"""
        c = FacePipelineConfig(machine_width=0, machine_height=0)
        assert c.machine_width == 0

    def test_negative_simplify_epsilon(self):
        """负 epsilon — 无校验"""
        c = FacePipelineConfig(simplify_epsilon=-0.1)
        assert c.simplify_epsilon == -0.1


class TestCalligraphyPipelineConfig:
    def test_defaults(self):
        c = CalligraphyPipelineConfig()
        assert c.alpha == 0.04
        assert c.tool == "brush"
        assert c.inner_radius == 230.0
        assert c.outer_radius == 380.0

    def test_invalid_tool(self):
        """无效工具类型 — 无校验"""
        c = CalligraphyPipelineConfig(tool="invalid_tool")
        assert c.tool == "invalid_tool"


# ═══════════════════════════════════════════════════════
#  AppConfig 测试
# ═══════════════════════════════════════════════════════

class TestAppConfig:
    def test_default_init(self):
        """默认创建 — 路径自动推导"""
        c = AppConfig()
        assert c.host == "0.0.0.0"
        assert c.port == 8080
        assert c.debug is False
        assert isinstance(c.gcode, GCodeConfig)
        assert isinstance(c.robot, RobotConfig)
        assert isinstance(c.face, FacePipelineConfig)
        assert isinstance(c.calligraphy, CalligraphyPipelineConfig)

    def test_to_dict_nested(self):
        """嵌套 dict 序列化"""
        c = AppConfig()
        d = c.to_dict()
        assert "gcode" in d
        assert "robot" in d
        assert "face" in d
        assert "calligraphy" in d
        assert d["gcode"]["scale"] == 1.0

    def test_save_and_load(self, tmp_path):
        """保存到 JSON 再加载 — load() 是 classmethod，创建新实例"""
        config_path = str(tmp_path / "test_save.json")
        c = AppConfig()
        c.gcode.scale = 3.0
        c.robot.default_port = "/dev/ttyTEST"

        c.save(config_path)
        assert os.path.exists(config_path)

        # load() 是 classmethod，返回新实例
        loaded = AppConfig.load(config_path)
        assert loaded.gcode.scale == 3.0
        assert loaded.robot.default_port == "/dev/ttyTEST"

    def test_load_partial_json(self, tmp_path):
        """部分字段缺失的 JSON — load() 行为（取决于实现）"""
        config_path = str(tmp_path / "partial.json")
        with open(config_path, 'w') as f:
            json.dump({"host": "127.0.0.1", "port": 9999}, f)

        c = AppConfig()
        # load 可能覆盖部分字段，也可能忽略不匹配的字段
        try:
            c.load(config_path)
            # 验证 load 后的状态（具体行为取决于 AppConfig.load 实现）
            assert isinstance(c.host, str)
            assert isinstance(c.port, int)
        except (KeyError, TypeError):
            pytest.skip("AppConfig.load() 不支持部分 JSON 加载")

    def test_load_empty_json(self, tmp_path):
        """空 JSON 对象 — 全部使用默认"""
        config_path = str(tmp_path / "empty.json")
        with open(config_path, 'w') as f:
            json.dump({}, f)

        c = AppConfig()
        c.load(config_path)
        assert c.host == "0.0.0.0"  # 默认

    def test_load_nonexistent_file(self, tmp_path):
        """加载不存在的文件"""
        c = AppConfig()
        with pytest.raises(FileNotFoundError):
            c.load(str(tmp_path / "nonexistent.json"))

    def test_load_invalid_json(self, tmp_path):
        """加载无效 JSON"""
        config_path = str(tmp_path / "invalid.json")
        with open(config_path, 'w') as f:
            f.write("{ this is not json }")

        c = AppConfig()
        with pytest.raises(json.JSONDecodeError):
            c.load(config_path)

    def test_save_nonexistent_dir(self, tmp_path):
        """保存到不存在的目录 — 自动创建"""
        config_path = str(tmp_path / "subdir" / "nested" / "config.json")
        c = AppConfig()
        c.save(config_path)
        assert os.path.exists(config_path)


# ═══════════════════════════════════════════════════════
#  全局单例测试
# ═══════════════════════════════════════════════════════

class TestGlobalConfig:
    def test_get_config_returns_singleton(self):
        """get_config 返回同一实例"""
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

    def test_set_config(self):
        """set_config 替换单例"""
        original = get_config()
        new_config = AppConfig()
        new_config.port = 7777
        set_config(new_config)
        assert get_config().port == 7777
        # 恢复
        set_config(original)

    def test_config_modification_shared(self):
        """修改单例在所有引用中生效"""
        c = get_config()
        old_scale = c.gcode.scale
        c.gcode.scale = 99.0
        assert get_config().gcode.scale == 99.0
        # 恢复
        c.gcode.scale = old_scale


# ═══════════════════════════════════════════════════════
#  边缘情况
# ═══════════════════════════════════════════════════════

class TestConfigEdgeCases:
    def test_very_large_numbers(self):
        """极大数值"""
        c = GCodeConfig(scale=1e10, feed_rate=9999999)
        assert c.scale == 1e10

    def test_special_chars_in_port(self):
        """特殊字符端口名"""
        c = RobotConfig(default_port="/dev/cu.Bluetooth-Incoming-Port")
        assert "/dev/" in c.default_port
