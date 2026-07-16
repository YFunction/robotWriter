"""
test_handwriting_pipeline.py — 手写板流水线测试

测试 HandwritingPipeline:
- 笔画采集 (pointer down/move/up)
- G-code 生成
- 流式传输
- 边缘情况 (空笔画、极值、并发)
"""

import time
import pytest
import threading
from unittest.mock import MagicMock, patch

from core.data_models import Point, Stroke
from pipelines.handwriting_pipeline import HandwritingPipeline


@pytest.fixture
def pipeline():
    """创建 HandwritingPipeline 实例"""
    return HandwritingPipeline(canvas_width=800, canvas_height=800)


@pytest.fixture
def pipeline_with_mock_robot(pipeline):
    """带 mock RobotController 的 pipeline"""
    mock_robot = MagicMock()
    mock_robot.is_connected = True
    mock_robot.send_command = MagicMock(return_value=True)
    pipeline.robot = mock_robot
    return pipeline


# ═══════════════════════════════════════════════════════
#  初始状态
# ═══════════════════════════════════════════════════════

class TestInitialState:
    def test_empty_on_init(self, pipeline):
        assert len(pipeline.strokes) == 0
        assert pipeline.current_stroke is None
        assert pipeline.streaming_enabled is False

    def test_gcode_gen_present(self, pipeline):
        assert pipeline.gcode_gen is not None

    def test_lock_present(self, pipeline):
        assert isinstance(pipeline._lock, type(threading.Lock()))

    def test_callbacks_empty(self, pipeline):
        assert len(pipeline._stroke_callbacks) == 0
        assert len(pipeline._gcode_callbacks) == 0


# ═══════════════════════════════════════════════════════
#  笔画采集
# ═══════════════════════════════════════════════════════

class TestStrokeCollection:
    """笔画采集测试"""

    def test_pointer_down_creates_stroke(self, pipeline):
        """pointer_down 创建新笔画"""
        pipeline.on_pointer_down(100, 200, 0.5)
        assert pipeline.current_stroke is not None
        assert pipeline.current_stroke.point_count == 1
        assert len(pipeline.strokes) == 0  # 还没 finish

    def test_pointer_move_adds_point(self, pipeline):
        """pointer_move 添加点"""
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_move(110, 210, 0.6)
        assert pipeline.current_stroke.point_count == 2

    def test_pointer_up_finishes_stroke(self, pipeline):
        """pointer_up 完成笔画并加入列表"""
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_up(120, 220, 0.7)
        assert pipeline.current_stroke is None
        assert len(pipeline.strokes) == 1
        assert pipeline.strokes[0].point_count == 2

    def test_pointer_move_without_down(self, pipeline):
        """无 pointer_down 的 move 被忽略"""
        pipeline.on_pointer_move(100, 200, 0.5)
        assert pipeline.current_stroke is None

    def test_pointer_up_without_down(self, pipeline):
        """无 pointer_down 的 up 被忽略"""
        pipeline.on_pointer_up(100, 200, 0.5)
        assert pipeline.current_stroke is None

    def test_multiple_strokes(self, pipeline):
        """多个笔画"""
        for stroke_idx in range(5):
            pipeline.on_pointer_down(100, 100 + stroke_idx * 10, 0.5)
            for move_idx in range(3):
                pipeline.on_pointer_move(
                    110 + move_idx * 5, 110 + stroke_idx * 10 + move_idx * 5, 0.6
                )
            pipeline.on_pointer_up(130, 130 + stroke_idx * 10, 0.7)
        assert len(pipeline.strokes) == 5


# ═══════════════════════════════════════════════════════
#  回调机制
# ═══════════════════════════════════════════════════════

class TestCallbacks:
    def test_stroke_callback_on_move(self, pipeline):
        """移动时触发笔画回调"""
        called = []
        pipeline._stroke_callbacks.append(lambda s: called.append(s))
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_move(110, 210, 0.6)
        assert len(called) >= 1

    def test_stroke_callback_on_up(self, pipeline):
        """抬笔时触发 G-code 回调"""
        finished = []
        pipeline._gcode_callbacks.append(lambda gcode: finished.append(gcode))
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_up(120, 220, 0.7)
        # G-code 回调在 pointer_up 中触发
        assert len(finished) >= 1


# ═══════════════════════════════════════════════════════
#  G-code 生成
# ═══════════════════════════════════════════════════════

class TestGCodeGeneration:
    def test_generate_gcode_empty(self, pipeline):
        """无笔画时生成 G-code"""
        result = pipeline.generate_gcode()
        assert len(result) > 0  # 至少有头部/尾部
        assert "G21" in result

    def test_generate_gcode_with_strokes(self, pipeline):
        """有笔画时生成完整 G-code"""
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_move(200, 300, 0.7)
        pipeline.on_pointer_up(300, 400, 0.9)
        result = pipeline.generate_gcode()
        assert "G0 X" in result
        assert "G1 Z" in result

    def test_generate_gcode_custom_params(self, pipeline):
        """generate_gcode 不接受参数（使用实例配置）"""
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_up(200, 300, 0.5)
        result = pipeline.generate_gcode()
        assert len(result) > 0


# ═══════════════════════════════════════════════════════
#  流式传输
# ═══════════════════════════════════════════════════════

class TestStreaming:
    def test_streaming_disabled_by_default(self, pipeline):
        assert not pipeline.streaming_enabled

    def test_toggle_streaming(self, pipeline):
        pipeline.streaming_enabled = True
        assert pipeline.streaming_enabled
        pipeline.streaming_enabled = False
        assert not pipeline.streaming_enabled

    def test_stream_down_connected(self, pipeline_with_mock_robot):
        """连接时流式下笔"""
        pipeline_with_mock_robot.streaming_enabled = True
        pipeline_with_mock_robot.on_pointer_down(100, 200, 0.5)
        # 至少调用了 send_command
        assert pipeline_with_mock_robot.robot.send_command.called

    def test_stream_move_connected(self, pipeline_with_mock_robot):
        """连接时流式移动"""
        pipeline_with_mock_robot.streaming_enabled = True
        pipeline_with_mock_robot.on_pointer_down(100, 200, 0.5)
        pipeline_with_mock_robot.robot.send_command.reset_mock()
        pipeline_with_mock_robot.on_pointer_move(110, 210, 0.6)
        # 流式传输中应该发送命令
        assert pipeline_with_mock_robot.robot.send_command.called

    def test_stream_disconnected_no_send(self, pipeline):
        """未连接时不发送"""
        mock_robot = MagicMock()
        mock_robot.is_connected = False
        pipeline.robot = mock_robot
        pipeline.streaming_enabled = True
        pipeline.on_pointer_down(100, 200, 0.5)
        assert not mock_robot.send_command.called

    def test_stream_disabled_no_send(self, pipeline_with_mock_robot):
        """流式关闭时不发送"""
        pipeline_with_mock_robot.streaming_enabled = False
        pipeline_with_mock_robot.on_pointer_down(100, 200, 0.5)
        assert not pipeline_with_mock_robot.robot.send_command.called


# ═══════════════════════════════════════════════════════
#  线程安全
# ═══════════════════════════════════════════════════════

class TestThreadSafety:
    def test_concurrent_pointer_events(self, pipeline):
        """并发笔事件 — 无竞态崩溃"""
        errors = []

        def simulate_events(start_x):
            try:
                pipeline.on_pointer_down(start_x, 100, 0.5)
                for i in range(20):
                    pipeline.on_pointer_move(start_x + i, 100 + i, 0.5 + i * 0.01)
                pipeline.on_pointer_up(start_x + 20, 120, 0.5)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=simulate_events, args=(i * 50,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 可能有 race condition 但不应崩溃
        # 笔画数可能少于线程数（因为锁竞争）
        assert len(errors) == 0, f"并发笔事件出错: {errors}"

    def test_generate_during_stroke(self, pipeline):
        """笔画进行中调用 generate_gcode"""
        pipeline.on_pointer_down(100, 200, 0.5)
        # 在笔画进行中生成 G-code — 不应崩溃
        result = pipeline.generate_gcode()
        assert len(result) > 0


# ═══════════════════════════════════════════════════════
#  边缘情况
# ═══════════════════════════════════════════════════════

class TestEdgeCases:
    def test_zero_pressure(self, pipeline):
        """零压感"""
        pipeline.on_pointer_down(100, 200, 0.0)
        pipeline.on_pointer_up(200, 300, 0.0)
        assert len(pipeline.strokes) == 1

    def test_negative_pressure(self, pipeline):
        """负压感 — 不校验"""
        pipeline.on_pointer_down(100, 200, -0.5)
        pipeline.on_pointer_up(200, 300, -1.0)
        assert len(pipeline.strokes) == 1

    def test_extreme_coordinates(self, pipeline):
        """极端坐标"""
        pipeline.on_pointer_down(1e9, 1e9, 0.5)
        pipeline.on_pointer_up(-1e9, -1e9, 0.5)
        assert len(pipeline.strokes) == 1

    def test_rapid_point_collection(self, pipeline):
        """大量点快速采集"""
        pipeline.on_pointer_down(0, 0, 0.5)
        # 模拟 5000 点采集
        for i in range(5000):
            pipeline.on_pointer_move(float(i), float(i), 0.5 + (i % 10) * 0.05)
        pipeline.on_pointer_up(5000, 5000, 0.5)
        assert pipeline.strokes[0].point_count >= 5000

    def test_clear_strokes(self, pipeline):
        """清除笔画"""
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_up(200, 300, 0.5)
        assert len(pipeline.strokes) == 1
        pipeline.clear()
        assert len(pipeline.strokes) == 0

    def test_undo_empty(self, pipeline):
        """空笔画撤销 — undo 不返回值"""
        pipeline.undo()
        assert len(pipeline.strokes) == 0  # 不崩溃

    def test_undo(self, pipeline):
        """撤销最后一笔"""
        pipeline.on_pointer_down(100, 200, 0.5)
        pipeline.on_pointer_up(200, 300, 0.5)
        assert len(pipeline.strokes) == 1
        pipeline.undo()
        assert len(pipeline.strokes) == 0
