"""
conftest.py — 共享 fixtures、mock 和辅助函数

所有测试模块共享的配置和工具。
"""

import os
import sys
import json
import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass

# ── 确保 robotWriter 包可导入 ──
PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)


# ═══════════════════════════════════════════════════════
#  Mock Serial 类 — 模拟 pyserial 行为
# ═══════════════════════════════════════════════════════

class MockSerial:
    """模拟 serial.Serial，用于测试 RobotController 而无需真实硬件"""

    def __init__(self, port=None, baudrate=115200, bytesize=8,
                 parity='N', stopbits=1, timeout=0.5, write_timeout=1.0,
                 dsrdtr=False, **kwargs):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.is_open = True
        self.in_waiting = 0
        self._buffer = []
        self._response_queue = []
        self.written_data = []

    def write(self, data):
        """记录写入并返回字节数"""
        self.written_data.append(data)
        return len(data)

    def readline(self):
        """从响应队列返回一行"""
        if self._response_queue:
            return self._response_queue.pop(0)
        return b""

    def enqueue_response(self, line: str):
        """测试辅助：入队一条响应"""
        self._response_queue.append((line + "\r\n").encode("utf-8"))

    def reset_input_buffer(self):
        """清空缓冲区"""
        self._buffer.clear()
        self._response_queue.clear()

    def close(self):
        self.is_open = False

    @property
    def inWaiting(self):
        return len(self._response_queue)


class MockSerialFactory:
    """Mock serial 模块工厂"""

    Serial = MockSerial
    EIGHTBITS = 8
    PARITY_NONE = 'N'
    STOPBITS_ONE = 1

    class SerialException(Exception):
        pass

    class tools:
        class list_ports:
            @staticmethod
            def comports():
                class FakePort:
                    def __init__(self, device, desc, hwid="", manufacturer="", serial_number=""):
                        self.device = device
                        self.description = desc
                        self.hwid = hwid
                        self.manufacturer = manufacturer
                        self.serial_number = serial_number
                return [
                    FakePort("/dev/ttyUSB0", "USB Serial Device"),
                    FakePort("/dev/ttyACM0", "ACM Serial Device"),
                ]


# ═══════════════════════════════════════════════════════
#  Fixtures
# ═══════════════════════════════════════════════════════

@pytest.fixture
def mock_serial():
    """提供一个 MockSerial 实例"""
    return MockSerial(port="/dev/ttyUSB0", baudrate=115200)


@pytest.fixture
def mock_serial_module():
    """Patch serial 模块为 mock 版本"""
    return MockSerialFactory


@pytest.fixture
def sample_points():
    """生成一组测试用采样点"""
    from core.data_models import Point
    return [
        Point(x=100, y=100, pressure=0.3, timestamp=0.0),
        Point(x=110, y=105, pressure=0.5, timestamp=0.1),
        Point(x=120, y=110, pressure=0.7, timestamp=0.2),
        Point(x=130, y=115, pressure=0.9, timestamp=0.3),
        Point(x=140, y=120, pressure=1.0, timestamp=0.4),
    ]


@pytest.fixture
def sample_stroke(sample_points):
    """生成一条测试笔画"""
    from core.data_models import Stroke
    stroke = Stroke()
    for p in sample_points:
        stroke.add_point(p)
    return stroke


@pytest.fixture
def sample_strokes(sample_stroke):
    """生成多条测试笔画"""
    stroke2 = sample_stroke  # alias
    return [sample_stroke, stroke2]


@pytest.fixture
def gcode_gen():
    """生成默认参数的 GCodeGenerator"""
    from core.gcode_utils import GCodeGenerator
    return GCodeGenerator()


@pytest.fixture
def app_config():
    """生成测试用 AppConfig"""
    from core.config import AppConfig
    return AppConfig()


@pytest.fixture
def robot_controller_mocked():
    """生成带 Mock serial 的 RobotController"""
    with patch.dict('sys.modules', {'serial': MockSerialFactory}):
        # 也需要让 robot_controller 内部重新导入
        import core.robot_controller as rc_mod
        # 强制设置 HAS_PYSERIAL = True
        rc_mod.HAS_PYSERIAL = True
        rc_mod.serial = MockSerialFactory
        rc_mod.serial.tools = MockSerialFactory.tools

        from core.robot_controller import RobotController
        controller = RobotController()
        yield controller
        # 清理
        controller.disconnect()


@pytest.fixture
def handwriting_pipeline():
    """生成 HandwritingPipeline 实例"""
    from pipelines.handwriting_pipeline import HandwritingPipeline
    return HandwritingPipeline(canvas_width=800, canvas_height=800)


@pytest.fixture
def text_pipeline():
    """生成 TextPipeline 实例"""
    from pipelines.text_pipeline import TextPipeline
    return TextPipeline()


# ═══════════════════════════════════════════════════════
#  Helper: 临时目录和文件
# ═══════════════════════════════════════════════════════

@pytest.fixture
def temp_config_file(tmp_path):
    """创建临时配置文件"""
    config_path = tmp_path / "test_config.json"
    data = {
        "gcode": {"scale": 1.0, "safe_z": 5.0, "surface_z": 0.0},
        "robot": {"baud_rate": 115200, "default_port": "/dev/ttyUSB0"},
        "face": {"machine_width": 100, "feedrate": 1500},
    }
    config_path.write_text(json.dumps(data))
    return str(config_path)


@pytest.fixture
def temp_upload_file(tmp_path):
    """创建临时图片文件（1x1 白色PNG）"""
    import struct
    import zlib

    def create_png(path, w=1, h=1):
        """生成最小有效 PNG"""
        def chunk(chunk_type, data):
            c = chunk_type + data
            crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
            return struct.pack(">I", len(data)) + c + crc

        sig = b'\x89PNG\r\n\x1a\n'
        ihdr = chunk(b'IHDR', struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        raw = b''
        for y in range(h):
            raw += b'\x00' + b'\xff\xff\xff' * w
        idat = chunk(b'IDAT', zlib.compress(raw))
        iend = chunk(b'IEND', b'')

        with open(path, 'wb') as f:
            f.write(sig + ihdr + idat + iend)

    filepath = tmp_path / "test_upload.png"
    create_png(str(filepath))
    return str(filepath)
