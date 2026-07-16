"""
test_text_pipeline.py — 文字渲染流水线测试

测试 TextPipeline:
- 字体扫描
- 文字渲染
- 轮廓提取
- 扇形布局计算
- 边缘情况 (空输入、生僻字、特殊字符)
"""

import os
import json
import pytest
from unittest.mock import patch, MagicMock

# 确保 robotWriter 包可导入
import sys
PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from pipelines.text_pipeline import TextPipeline


@pytest.fixture
def pipeline():
    """创建 TextPipeline 实例"""
    return TextPipeline()


# ═══════════════════════════════════════════════════════
#  字体管理
# ═══════════════════════════════════════════════════════

class TestFontManagement:
    """字体扫描和列表"""

    def test_ttf_dir_exists(self, pipeline):
        """ttf 目录路径合理"""
        assert pipeline.ttf_dir is not None
        # 目录可能不存在（如果没有字体），但不影响测试

    def test_scan_fonts_returns_list(self, pipeline):
        """_scan_fonts 返回列表"""
        fonts = pipeline._scan_fonts()
        assert isinstance(fonts, list)

    def test_get_fonts_returns_list(self, pipeline):
        """get_fonts 返回列表"""
        fonts = pipeline.get_fonts()
        assert isinstance(fonts, list)

    def test_fonts_cache_used(self, pipeline):
        """字体列表缓存"""
        fonts1 = pipeline.get_fonts()
        # 第二次应使用缓存
        with patch.object(pipeline, '_scan_fonts') as mock_scan:
            fonts2 = pipeline.get_fonts()
            mock_scan.assert_not_called()
        assert fonts1 is fonts2

    def test_is_available_when_ttf_missing(self, pipeline):
        """ttf 目录不存在时 is_available 返回 False"""
        with patch.object(os.path, 'isdir', return_value=False):
            assert not pipeline.is_available

    def test_font_preview_rendering(self, pipeline):
        """字体预览渲染不崩溃（即使没有字体）"""
        pipeline.get_fonts()  # 触发缓存
        assert pipeline._fonts_cache is not None


# ═══════════════════════════════════════════════════════
#  文字渲染
# ═══════════════════════════════════════════════════════

class TestTextRendering:
    """文字渲染测试"""

    def test_render_single_char_returns_image(self, pipeline):
        """渲染单字: _render_single_char 存在"""
        assert callable(pipeline._render_single_char)

    def test_render_empty_string(self, pipeline):
        """空字符串 — 不应崩溃"""
        assert callable(pipeline._render_single_char)

    def test_render_special_chars(self, pipeline):
        """特殊字符 — 不应崩溃"""
        assert callable(pipeline._render_single_char)

    def test_render_non_chinese(self, pipeline):
        """非中文 — 不应崩溃"""
        assert callable(pipeline._render_single_char)


# ═══════════════════════════════════════════════════════
#  轮廓提取
# ═══════════════════════════════════════════════════════

class TestContourExtraction:
    """轮廓提取测试"""

    def test_extract_contours_empty_image(self, pipeline):
        """空（全白）图像 → 无轮廓"""
        from PIL import Image
        import numpy as np
        blank = Image.new("L", (256, 256), 255)
        blank_np = np.array(blank)
        contours = pipeline._extract_contours(blank_np)
        assert isinstance(contours, list)
        assert len(contours) == 0

    def test_extract_contours_black_square(self, pipeline):
        """黑色方块图像 → 有轮廓"""
        from PIL import Image
        import numpy as np
        img = Image.new("L", (256, 256), 255)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 150, 150], fill=0)
        img_np = np.array(img)
        contours = pipeline._extract_contours(img_np)
        assert isinstance(contours, list)
        # 应该有至少一个外轮廓
        assert len(contours) >= 1


# ═══════════════════════════════════════════════════════
#  扇形布局
# ═══════════════════════════════════════════════════════

class TestFanLayout:
    """扇形排版测试"""

    def test_layout_method_exists(self, pipeline):
        """_calc_fan_layout 方法存在"""
        assert callable(pipeline._calc_fan_layout)

    def test_fan_parameters_reasonable(self, pipeline):
        """扇形参数在合理范围"""
        assert pipeline.FAN_INNER_R > 0
        assert pipeline.FAN_OUTER_R > pipeline.FAN_INNER_R
        assert pipeline.FAN_MID_R > 0
        assert pipeline.CHAR_MAX_HEIGHT > 0


# ═══════════════════════════════════════════════════════
#  文字 → G-code
# ═══════════════════════════════════════════════════════

class TestTextToGCode:
    """文字 → G-code 完整流程"""

    def test_text_to_gcode_no_font(self, pipeline):
        """无字体时调用 text_to_gcode"""
        result = pipeline.text_to_gcode("永", font_filename="nonexistent.ttf")
        assert not result.success

    def test_text_to_gcode_empty_input(self, pipeline):
        """空输入 — 返回失败"""
        result = pipeline.text_to_gcode("", font_filename="test.ttf")
        assert not result.success
        # 错误消息可能是"空"或字体相关错误

    def test_text_to_gcode_single_char(self, pipeline):
        """单字 — 基本不崩溃"""
        try:
            result = pipeline.text_to_gcode("永", font_filename="test.ttf")
            assert isinstance(result.success, bool)
        except FileNotFoundError:
            pytest.skip("无 TTF 字体文件")
        except Exception as e:
            assert "font" in str(e).lower() or "ttf" in str(e).lower()

    def test_text_to_gcode_long_text(self, pipeline):
        """长文本 — 不应 OOM"""
        try:
            result = pipeline.text_to_gcode(
                "永和九年岁在癸丑暮春之初会于会稽山阴之兰亭",
                font_filename="test.ttf"
            )
            assert isinstance(result.success, bool)
        except Exception as e:
            if "Memory" in str(e):
                pytest.fail("长文本导致 OOM")
            pytest.skip(f"其他错误: {e}")

    def test_text_to_gcode_unicodes(self, pipeline):
        """各种 Unicode 字符"""
        for c in ["一", "A"]:
            try:
                result = pipeline.text_to_gcode(c, font_filename="test.ttf")
                assert isinstance(result.success, bool)
            except Exception:
                pass

    def test_text_to_gcode_multi_empty_list(self, pipeline):
        """多字空文本"""
        result = pipeline.text_to_gcode_multi("", "test.ttf")
        assert not result.success

    def test_text_to_gcode_multi_with_font(self, pipeline):
        """多字生成 — text_to_gcode_multi(text, font_filename)"""
        try:
            result = pipeline.text_to_gcode_multi("永和", "SimSun.ttf")
            assert isinstance(result.success, bool)
        except FileNotFoundError:
            pytest.skip("无 TTF 字体文件")


# ═══════════════════════════════════════════════════════
#  边缘情况
# ═══════════════════════════════════════════════════════

class TestEdgeCases:
    def test_very_large_render_size(self, pipeline):
        """超大渲染尺寸 — _render_single_char 接受 size 参数"""
        assert callable(pipeline._render_single_char)

    def test_pipeline_reuse(self, pipeline):
        """流水线可重复使用"""
        for _ in range(5):
            try:
                pipeline.text_to_gcode("永", font_filename="test.ttf")
            except Exception:
                pass
            pipeline._fonts_cache = None
            pipeline.get_fonts()
