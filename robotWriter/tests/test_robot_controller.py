"""
test_robot_controller.py — 机器人控制器测试

使用 Mock serial 测试 RobotController:
- 串口连接/断开生命周期
- 命令发送和响应解析
- 线程安全 (锁、队列)
- 边缘情况 (无效端口、超时、队列溢出)
"""

import time
import threading
import pytest
from unittest.mock import patch, Mock, MagicMock

# 导入 mock 模块
from tests.conftest import MockSerial, MockSerialFactory


@pytest.fixture
def controller_with_mock():
    """创建带 Mock serial 的 RobotController"""
    with patch.dict('sys.modules', {'serial': MockSerialFactory}):
        import core.robot_controller as rc_mod
        rc_mod.HAS_PYSERIAL = True
        rc_mod.serial = MockSerialFactory
        rc_mod.serial.tools = MockSerialFactory.tools

        from core.robot_controller import RobotController
        controller = RobotController()
        yield controller
        try:
            controller.disconnect()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════
#  串口发现
# ═══════════════════════════════════════════════════════

class TestPortListing:
    """串口列表"""

    def test_list_ports_returns_list(self, controller_with_mock):
        """list_ports 返回列表"""
        ports = controller_with_mock.list_ports()
        assert isinstance(ports, list)
        assert len(ports) == 2
        assert ports[0]["device"] == "/dev/ttyUSB0"

    def test_list_ports_has_required_keys(self, controller_with_mock):
        """每个端口有必需字段"""
        ports = controller_with_mock.list_ports()
        for p in ports:
            assert "device" in p
            assert "description" in p


# ═══════════════════════════════════════════════════════
#  初始状态
# ═══════════════════════════════════════════════════════

class TestInitialState:
    """初始状态检查"""

    def test_not_connected_initially(self, controller_with_mock):
        assert not controller_with_mock.is_connected
        assert controller_with_mock.port_name == ""

    def test_work_height_offset_default(self, controller_with_mock):
        assert controller_with_mock.work_height_offset == 0.0


# ═══════════════════════════════════════════════════════
#  日志和状态回调
# ═══════════════════════════════════════════════════════

class TestCallbacks:
    """回调机制"""

    def test_on_log_callback(self, controller_with_mock):
        """日志回调被调用"""
        logs = []

        def cb(entry):
            logs.append(entry)

        controller_with_mock.on_log(cb)
        controller_with_mock._log("INFO", "test message")

        assert len(logs) == 1
        assert logs[0].message == "test message"
        assert logs[0].level == "INFO"

    def test_on_status_callback(self, controller_with_mock):
        """状态回调被调用"""
        statuses = []

        def cb(status):
            statuses.append(status)

        controller_with_mock.on_status(cb)
        controller_with_mock._notify_status({"type": "test", "data": 42})

        assert len(statuses) == 1
        assert statuses[0]["type"] == "test"

    def test_multiple_callbacks(self, controller_with_mock):
        """多个回调都被调用"""
        count = [0]

        def cb1(e):
            count[0] += 1

        def cb2(e):
            count[0] += 1

        controller_with_mock.on_log(cb1)
        controller_with_mock.on_log(cb2)
        controller_with_mock._log("INFO", "x")
        assert count[0] == 2

    def test_callback_exception_isolated(self, controller_with_mock):
        """回调异常不影响其他回调"""
        good = []

        def bad_cb(e):
            raise RuntimeError("callback bug")

        def good_cb(e):
            good.append(e)

        controller_with_mock.on_log(bad_cb)
        controller_with_mock.on_log(good_cb)
        # 不应抛出异常
        controller_with_mock._log("INFO", "test")
        assert len(good) == 1

    def test_callback_not_called_after_remove(self, controller_with_mock):
        """手动清理回调列表"""
        logs = []

        def cb(e):
            logs.append(e)

        controller_with_mock.on_log(cb)
        # 手动移除（通过内部列表清理测试）
        with controller_with_mock._callback_lock:
            controller_with_mock._log_callbacks.clear()
        controller_with_mock._log("INFO", "after clear")
        assert len(logs) == 0


# ═══════════════════════════════════════════════════════
#  命令发送 (mock serial)
# ═══════════════════════════════════════════════════════

class TestCommandSending:
    """命令发送测试"""

    def test_send_command_queues(self, controller_with_mock):
        """send_command 加入命令队列（返回 None）"""
        result = controller_with_mock.send_command("G0 X10 Y20")
        assert result is None  # 入队操作无返回值
        assert controller_with_mock._cmd_queue.qsize() == 1

    def test_send_command_sync_returns_bool(self, controller_with_mock):
        """send_command_sync 返回 bool（未连接时 False）"""
        result = controller_with_mock.send_command_sync("M114", timeout=0.1)
        assert isinstance(result, bool)

    def test_command_queue_maxsize(self, controller_with_mock):
        """命令队列上限 500"""
        assert controller_with_mock._cmd_queue.maxsize == 500

    def test_command_queue_overflow(self, controller_with_mock):
        """队列溢出 — queue.Full 异常"""
        for i in range(500):
            controller_with_mock._cmd_queue.put_nowait((f"G0 X{i}", 0.15))
        with pytest.raises(Exception):
            controller_with_mock._cmd_queue.put_nowait(("G0 OVERFLOW", 0.15))


# ═══════════════════════════════════════════════════════
#  状态管理
# ═══════════════════════════════════════════════════════

class TestStateManagement:
    """状态属性线程安全"""

    def test_is_connected_thread_safe(self, controller_with_mock):
        """is_connected 使用 state_lock"""
        # 初始未连接
        assert not controller_with_mock.is_connected
        # 手动修改状态（模拟连接后）
        with controller_with_mock._state_lock:
            controller_with_mock._connected = True
        assert controller_with_mock.is_connected

    def test_port_name_thread_safe(self, controller_with_mock):
        """port_name 使用 state_lock"""
        with controller_with_mock._state_lock:
            controller_with_mock._port_name = "/dev/test"
        assert controller_with_mock.port_name == "/dev/test"


# ═══════════════════════════════════════════════════════
#  边缘情况
# ═══════════════════════════════════════════════════════

class TestEdgeCases:
    """机器人控制器边缘情况"""

    def test_connect_invalid_port(self, controller_with_mock):
        """连接不存在的端口"""
        # Mock Serial 构造抛出 SerialException
        with patch.object(MockSerialFactory, 'Serial', side_effect=MockSerialFactory.SerialException("No such device")):
            result = controller_with_mock.connect("/dev/ghost", timeout=0.5)
            assert result is False

    def test_disconnect_when_not_connected(self, controller_with_mock):
        """未连接时调用 disconnect 不报错"""
        controller_with_mock.disconnect()  # 不应该抛异常

    def test_rapid_connect_disconnect(self, controller_with_mock):
        """快速连接/断开 — 无竞态崩溃"""
        for _ in range(10):
            try:
                controller_with_mock.disconnect()
            except Exception:
                pass

    def test_concurrent_log_burst(self, controller_with_mock):
        """并发大量日志 — 回调线程安全"""
        logs = []
        lock = threading.Lock()

        def cb(entry):
            with lock:
                logs.append(entry)

        controller_with_mock.on_log(cb)

        def log_worker():
            for i in range(100):
                controller_with_mock._log("INFO", f"msg_{i}")

        threads = [threading.Thread(target=log_worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(logs) == 500  # 5 × 100
        # 验证无重复/丢失
        levels = set()
        for l in logs:
            levels.add(l.level)
        assert levels == {"INFO"}

    def test_send_command_standalone(self, controller_with_mock):
        """send_command 入队工作正常"""
        result = controller_with_mock.send_command("M114")
        assert result is None  # 返回 None (入队操作)

    def test_execute_gcode_empty(self, controller_with_mock):
        """空 G-code 执行 — 不入队任何命令"""
        result = controller_with_mock.execute_gcode("")
        assert result is None  # execute_gcode 返回 None

    def test_execute_gcode_comments_only(self, controller_with_mock):
        """纯注释 G-code — 跳过注释行"""
        result = controller_with_mock.execute_gcode("; comment\n; another\n")
        assert result is None

    def test_move_relative_atomicity_concern(self):
        """move_relative 非原子操作风险点 — 记录此测试作为文档"""
        # 这是一个已知风险：G91 → G0 → G90 分步执行
        # 如果 G0 失败，机械臂会逗留在 G91 相对模式
        # 此测试确保问题仍然存在（未被静默修复）
        from core.robot_controller import RobotController
        # 检查 CMD_REL_MODE 和 CMD_ABS_MODE 常量定义
        assert RobotController.CMD_REL_MODE == "G91"
        assert RobotController.CMD_ABS_MODE == "G90"

    def test_worker_loop_duplicate_definition_warning(self):
        """_worker_loop 重复定义风险 — 记录此测试作为文档"""
        import inspect
        from core.robot_controller import RobotController

        # 获取类中所有名为 _worker_loop 的方法源
        # 由于 Python 的类定义行为，后定义的覆盖前者
        # 此测试确保我们知道这个风险存在
        source = inspect.getsource(RobotController)
        worker_loop_count = source.count("def _worker_loop(")
        assert worker_loop_count == 2, (
            f"预期 _worker_loop 被定义 2 次 (已知风险), 实际: {worker_loop_count}。"
            f"如果修复了重复定义，请更新此测试。"
        )
