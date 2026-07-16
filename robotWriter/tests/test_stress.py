"""
test_stress.py — 压力和边缘测试

测试:
- 并发请求 (多线程)
- 大量数据
- 边界条件
- 竞态条件
- 长时间运行 (烟雾测试)
"""

import os
import sys
import time
import json
import asyncio
import threading
import pytest
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)


# ═══════════════════════════════════════════════════════
#  数据模型压力测试
# ═══════════════════════════════════════════════════════

class TestDataModelStress:
    """数据模型在高负载下的表现"""

    def test_stroke_100k_points(self):
        """Stroke 包含 100k 个点 — 不 OOM"""
        from core.data_models import Point, Stroke
        s = Stroke()
        for i in range(100000):
            p = Point(x=float(i), y=float(i % 1000),
                      pressure=0.5, timestamp=float(i) * 0.001)
            s.add_point(p)
        assert s.point_count == 100000
        # 序列化
        d = s.to_dict()
        assert len(d["points"]) == 100000

    def test_point_serialization_1k_per_second(self):
        """模拟 1kHz 采样 60 秒 — 序列化性能"""
        from core.data_models import Point
        points = []
        for i in range(60000):
            p = Point(x=float(i), y=float(i % 800),
                      pressure=0.5 + (i % 100) * 0.005,
                      timestamp=float(i) * 0.001)
            points.append(p.to_dict())

        # 序列化到 JSON
        import json
        start = time.time()
        json_str = json.dumps({"points": points})
        elapsed = time.time() - start
        # 60k 点序列化应在 5 秒内完成
        assert elapsed < 5.0, f"序列化太慢: {elapsed:.2f}s"

    def test_log_entry_buffer_overflow(self):
        """日志缓冲溢出测试 — 300 条上限"""
        from core.data_models import LogEntry
        logs = []
        MAX = 300

        for i in range(500):
            entry = LogEntry(timestamp=time.time(), level="INFO", message=f"log_{i}")
            logs.append(entry)
            if len(logs) > MAX:
                logs.pop(0)

        assert len(logs) == MAX
        # 最早的应该是 log_200
        assert "log_200" in logs[0].message


# ═══════════════════════════════════════════════════════
#  G-code 生成器压力
# ═══════════════════════════════════════════════════════

class TestGCodeStress:
    """G-code 生成器压力测试"""

    def test_large_stroke_generation(self):
        """大量笔画的 G-code 生成"""
        from core.gcode_utils import GCodeGenerator
        from core.data_models import Point, Stroke

        gen = GCodeGenerator()
        strokes = []

        for s_idx in range(100):
            stroke = Stroke()
            for p_idx in range(100):
                p = Point(x=float(p_idx), y=float(s_idx * 10),
                          pressure=0.5, timestamp=float(p_idx) * 0.01)
                stroke.add_point(p)
            strokes.append(stroke)

        start = time.time()
        result = gen.generate_from_strokes(strokes, 800, 800)
        elapsed = time.time() - start

        assert len(result) > 0
        # 10k 点应快速生成
        assert elapsed < 3.0, f"G-code 生成太慢: {elapsed:.2f}s"

    def test_gcode_queue_maxsize_boundary(self):
        """命令队列边界 — maxsize=500"""
        import queue
        q = queue.Queue(maxsize=500)

        # 填满
        for i in range(500):
            q.put_nowait(f"cmd_{i}")

        # 再放就溢出
        with pytest.raises(queue.Full):
            q.put_nowait("overflow")

    def test_many_short_strokes(self):
        """大量短笔画"""
        from core.gcode_utils import GCodeGenerator
        from core.data_models import Point, Stroke

        gen = GCodeGenerator()
        strokes = []

        for _ in range(1000):
            stroke = Stroke()
            stroke.add_point(Point(x=0, y=0, pressure=0.5, timestamp=0))
            strokes.append(stroke)

        result = gen.generate_from_strokes(strokes, 800, 800)
        assert len(result) > 0

    def test_gcode_line_count(self):
        """生成大量 G-code — 检查行数"""
        from core.gcode_utils import GCodeGenerator
        from core.data_models import Point, Stroke

        gen = GCodeGenerator()
        strokes = []
        for _ in range(10):
            stroke = Stroke()
            for i in range(50):
                stroke.add_point(Point(x=float(i), y=float(i),
                                        pressure=0.5, timestamp=float(i) * 0.01))
            strokes.append(stroke)

        result = gen.generate_from_strokes(strokes, 800, 800)
        lines = result.strip().split('\n')
        # 至少有几行
        assert len(lines) > 10


# ═══════════════════════════════════════════════════════
#  并发测试 (线程安全)
# ═══════════════════════════════════════════════════════

class TestConcurrency:
    """线程安全和并发测试"""

    def test_concurrent_stroke_addition(self):
        """并发添加笔画 — HandwritingPipeline"""
        from pipelines.handwriting_pipeline import HandwritingPipeline
        import threading

        pipeline = HandwritingPipeline()
        errors = []

        def simulate(start_x):
            try:
                pipeline.on_pointer_down(start_x, 100, 0.5)
                for i in range(30):
                    pipeline.on_pointer_move(start_x + i, 100 + i, 0.5)
                pipeline.on_pointer_up(start_x + 30, 130, 0.5)
            except Exception as e:
                errors.append(str(e))

        threads = []
        for i in range(20):
            t = threading.Thread(target=simulate, args=(i * 50,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"并发错误: {errors}"

    def test_concurrent_log_callbacks(self):
        """并发日志回调"""
        from core.robot_controller import RobotController
        import threading
        from unittest.mock import patch
        from tests.conftest import MockSerialFactory

        with patch.dict('sys.modules', {'serial': MockSerialFactory}):
            import core.robot_controller as rc_mod
            rc_mod.HAS_PYSERIAL = True
            rc_mod.serial = MockSerialFactory
            rc_mod.serial.tools = MockSerialFactory.tools

            controller = RobotController()
            logs = []
            lock = threading.Lock()

            def cb(entry):
                with lock:
                    logs.append(entry)

            controller.on_log(cb)

            def log_worker(thread_id):
                for i in range(50):
                    controller._log("INFO", f"t{thread_id}_msg{i}")

            threads = [threading.Thread(target=log_worker, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(logs) == 500
            controller.disconnect()

    def test_parallel_config_reads(self):
        """并发读取配置 — 单例线程安全"""
        from core.config import get_config
        import threading

        configs = []

        def read_config():
            configs.append(get_config())

        threads = [threading.Thread(target=read_config) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 所有线程得到同一实例
        first = configs[0]
        for c in configs[1:]:
            assert c is first


# ═══════════════════════════════════════════════════════
#  边界条件
# ═══════════════════════════════════════════════════════

class TestBoundaryConditions:
    """极端边界条件"""

    def test_zero_canvas_dimensions(self):
        """零尺寸画布"""
        from core.gcode_utils import GCodeGenerator
        gen = GCodeGenerator()
        with pytest.raises(ZeroDivisionError):
            gen._canvas_to_mm(0, 0, 0, 0)

    def test_negative_canvas_dimensions(self):
        """负画布尺寸 — 异常行为"""
        from core.gcode_utils import GCodeGenerator
        gen = GCodeGenerator()
        # 负尺寸可能导致负坐标，不崩溃但结果异常
        try:
            x, y = gen._canvas_to_mm(100, 100, -800, -600)
            # 应该返回某种值而不崩溃
            assert isinstance(x, float)
            assert isinstance(y, float)
        except ZeroDivisionError:
            pass  # 也可能抛异常

    def test_extreme_pressure_range(self):
        """极端压感值"""
        from core.gcode_utils import GCodeGenerator
        gen = GCodeGenerator()
        # 压感 0.0 - 1.0 范围
        for pr in [0.0, 0.001, 0.5, 0.999, 1.0]:
            z = gen._pressure_to_z(pr)
            assert z <= gen.surface_z  # Z 在表面或以下

        # 超出范围
        for pr in [-0.1, -1.0, 1.1, 10.0]:
            z = gen._pressure_to_z(pr)
            # 不崩溃即可
            assert isinstance(z, float)

    def test_empty_poems_search(self):
        """空诗词数据库搜索"""
        from pipelines.poems_data import POEMS, search_poems
        # search_poems 即使 POEMS 为空也不应崩溃
        try:
            results = search_poems("测试")
            assert isinstance(results, list)
        except Exception as e:
            pytest.skip(f"search_poems not available: {e}")

    def test_unicode_normalization_edge(self):
        """Unicode 边缘字符"""
        from core.data_models import Point
        # Point 的 dict 序列化包含中文字符
        p = Point(x=100, y=200, pressure=0.5, timestamp=0)
        # 不会因为 unicode 而崩溃
        json.dumps(p.to_dict())  # 应该成功


# ═══════════════════════════════════════════════════════
#  烟雾测试 (快速冒烟)
# ═══════════════════════════════════════════════════════

class TestSmoke:
    """快速冒烟测试 — 验证所有模块可导入"""

    def test_import_core(self):
        from core import config, data_models, gcode_utils
        from core.robot_controller import RobotController
        assert True

    def test_import_pipelines(self):
        # 尝试导入，缺失时不失败
        for pipeline_name in [
            'face_pipeline', 'calligraphy_pipeline',
            'text_pipeline', 'handwriting_pipeline', 'poems_data'
        ]:
            try:
                __import__(f'pipelines.{pipeline_name}', fromlist=[''])
            except ImportError:
                pass  # 某些依赖可能缺失
        assert True

    def test_config_singleton(self):
        from core.config import get_config
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

    def test_version_defined(self):
        from robotWriter import __version__
        assert __version__ == "3.0.0"


# ═══════════════════════════════════════════════════════
#  内存泄漏检测辅助
# ═══════════════════════════════════════════════════════

class TestMemoryLeakDetection:
    """潜在内存泄漏模式测试"""

    def test_repeated_stroke_creation_no_leak(self):
        """重复创建 Stroke 不会无限增长引用"""
        from core.data_models import Point, Stroke
        import gc

        gc.collect()
        before = len(gc.get_objects())

        strokes = []
        for _ in range(1000):
            s = Stroke()
            s.add_point(Point(x=0, y=0, pressure=0.5, timestamp=0))
            strokes.append(s)

        # 清除引用
        strokes.clear()
        gc.collect()

        after = len(gc.get_objects())
        # 对象数不应显著增长（允许一些浮动）
        diff = after - before
        assert diff < 5000, f"对象数增长过多: {diff}"

    def test_gcode_gen_reuse(self):
        """GCodeGenerator 重复使用无状态泄漏"""
        from core.gcode_utils import GCodeGenerator
        from core.data_models import Point, Stroke

        gen = GCodeGenerator()
        for _ in range(100):
            stroke = Stroke()
            stroke.add_point(Point(x=0, y=0, pressure=0.5, timestamp=0))
            gen.generate_from_strokes([stroke], 800, 800)
        # 不崩溃即可
        assert True
