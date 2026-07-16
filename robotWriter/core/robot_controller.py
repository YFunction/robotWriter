"""
robot_controller.py — 统一 DexArm 机械臂串口控制器

提供：
- 线程安全的命令队列
- 日志回调和状态通知
- 串口自动发现
- 设备初始化和校准
"""

import threading
import time
import queue
from typing import Optional, Callable, List, Dict

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False


from .data_models import LogEntry


class RobotController:
    """DexArm 机械臂控制器（线程安全）

    协议: 115200-8N1, 命令以 \\r\\n 结束
    响应: ok\\r\\n (成功) / unknow command\\r\\n (失败)
    """

    # ── 常量 ──
    BAUD_RATE = 115200
    CMD_TERMINATOR = "\r\n"
    RESP_OK = "ok"
    RESP_START = "start"
    RESP_UNKNOWN = "unknow command"

    # GCode 指令
    CMD_HOME = "M1112"
    CMD_FAST_MODE = "M2001"
    CMD_LINEAR_MODE = "M2000"
    CMD_PEN_MODULE = "M888 P0"
    CMD_EMERGENCY_STOP = "M81"
    CMD_GET_POS = "M114"
    CMD_SET_ORIGIN = "G92 X0 Y0 Z0"
    CMD_RESET_ORIGIN = "G92.1"
    CMD_ABS_MODE = "G90"
    CMD_REL_MODE = "G91"
    CMD_SOFT_RESTART = "M2007"
    CMD_MOTORS_ON = "M17"
    CMD_MOTORS_OFF = "M18"

    def __init__(self):
        if not HAS_PYSERIAL:
            raise ImportError("pyserial 未安装，请运行: pip install pyserial>=3.5")

        self._serial: Optional[serial.Serial] = None
        self._serial_lock = threading.Lock()       # 保护串口读写（含写+读响应）
        self._state_lock = threading.Lock()         # 保护 _connected, _port_name, _running
        self._cmd_queue: queue.Queue = queue.Queue(maxsize=500)  # 限制队列大小防止内存暴涨
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._connected = False
        self._port_name = ""

        # 工作高度偏移（加到所有 Z 坐标上）
        self.work_height_offset = 0.0

        # 回调列表（线程安全）
        self._log_callbacks: List[Callable[[LogEntry], None]] = []
        self._status_callbacks: List[Callable[[dict], None]] = []
        self._callback_lock = threading.Lock()

    # ═══════════════════════════════════════════════════════════
    #  日志与状态回调
    # ═══════════════════════════════════════════════════════════

    def _log(self, level: str, message: str, detail: str = ""):
        entry = LogEntry(timestamp=time.time(), level=level,
                         message=message, detail=detail)
        with self._callback_lock:
            cbs = list(self._log_callbacks)
        for cb in cbs:
            try:
                cb(entry)
            except Exception:
                pass

    def on_log(self, callback: Callable[[LogEntry], None]):
        with self._callback_lock:
            self._log_callbacks.append(callback)

    def on_status(self, callback: Callable[[dict], None]):
        with self._callback_lock:
            self._status_callbacks.append(callback)

    def _notify_status(self, status: dict):
        with self._callback_lock:
            cbs = list(self._status_callbacks)
        for cb in cbs:
            try:
                cb(status)
            except Exception:
                pass

    # ═══════════════════════════════════════════════════════════
    #  串口管理
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def list_ports() -> List[Dict]:
        """列出可用串口"""
        if not HAS_PYSERIAL:
            return []
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append({
                "device": p.device,
                "description": p.description or p.device,
                "hwid": p.hwid,
                "manufacturer": p.manufacturer,
                "serial_number": p.serial_number,
            })
        return ports

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._connected

    @property
    def port_name(self) -> str:
        with self._state_lock:
            return self._port_name

    # ═══════════════════════════════════════════════════════════
    #  连接 / 断开
    # ═══════════════════════════════════════════════════════════

    def connect(self, port: str, timeout: float = 10.0) -> bool:
        """打开串口并等待 DexArm 启动信号（线程安全）"""
        with self._state_lock:
            if self._connected:
                self._disconnect_locked()

        self._log("INFO", f"正在打开串口 {port} (115200-8N1)")

        try:
            with self._serial_lock:
                self._serial = serial.Serial(
                    port=port,
                    baudrate=self.BAUD_RATE,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0.5,
                    write_timeout=1.0,
                    dsrdtr=False,
                )
            with self._state_lock:
                self._port_name = port
            self._log("INFO", f"串口 {port} 打开成功")
        except serial.SerialException as e:
            self._log("ERROR", f"无法打开串口 {port}", str(e))
            return False

        # 等待设备存活信号
        self._log("INFO", f"等待设备存活信号 (超时={timeout}s)...")
        start_time = time.time()
        device_alive = False

        while time.time() - start_time < timeout:
            try:
                with self._serial_lock:
                    if self._serial and self._serial.in_waiting:
                        line = self._serial.readline().decode("utf-8", errors="ignore").strip()
                        if line:
                            self._log("RECV", line)
                            low = line.lower()
                            if self.RESP_START in low or "wait" in low:
                                self._log("INFO", f"检测到存活信号: '{line}'")
                                device_alive = True
                                break
                    else:
                        time.sleep(0.1)
            except Exception:
                time.sleep(0.1)

        if not device_alive:
            self._log("ERROR", "连接超时: 未收到存活信号")
            with self._serial_lock:
                if self._serial:
                    self._serial.close()
                    self._serial = None
            return False

        with self._state_lock:
            self._connected = True

        time.sleep(0.5)
        with self._serial_lock:
            if self._serial:
                self._serial.reset_input_buffer()

        # 初始化设备
        if not self._init_device():
            self._log("ERROR", "设备初始化失败")
            with self._serial_lock:
                if self._serial:
                    self._serial.close()
                    self._serial = None
            with self._state_lock:
                self._connected = False
            return False

        self._start_worker()
        self._notify_status({"type": "connected", "port": port})
        self._log("INFO", f"设备连接成功 {port}")
        return True

    def _disconnect_locked(self):
        """断开连接（调用方必须持有 _state_lock）"""
        self._running = False

    def disconnect(self):
        """断开串口连接（线程安全）"""
        with self._state_lock:
            self._running = False
            worker = self._worker_thread
            self._worker_thread = None

        if worker and worker.is_alive():
            worker.join(timeout=2.0)

        with self._serial_lock:
            if self._serial and self._serial.is_open:
                try:
                    self._serial.close()
                except Exception:
                    pass
            self._serial = None

        with self._state_lock:
            self._connected = False
            self._port_name = ""

        self._notify_status({"type": "disconnected"})
        self._log("INFO", "设备已断开")

    def _init_device(self) -> bool:
        """初始化设备：归零、设置模式、笔模块、坐标系"""
        init_sequence = [
            (self.CMD_HOME, "归零 Home", 5.0),
            (self.CMD_LINEAR_MODE, "直线模式", 0.15),
            (self.CMD_PEN_MODULE, "夹笔模块", 0.15),
            (self.CMD_ABS_MODE, "绝对定位", 0.15),
            ("G0 F3000", "默认速度", 0.15),
        ]

        for cmd, desc, wait in init_sequence:
            with self._serial_lock:
                if not self._serial or not self._serial.is_open:
                    self._log("ERROR", f"初始化中断: 串口已断开 ({desc})")
                    return False
            self._log("SEND", f"{cmd}  ({desc})")
            # Home 命令超时设为 10s，其他用 2s
            t = 10.0 if cmd == self.CMD_HOME else 2.0
            if not self._send_raw(cmd, timeout=t):
                self._log("ERROR", f"初始化失败: {desc}")
                return False
            time.sleep(wait)

        self._log("INFO", "设备初始化完成")
        return True

    def _start_worker(self):
        """启动后台命令处理线程"""
        with self._state_lock:
            self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def _worker_loop(self):
        """后台工作循环：从队列取出命令并发送"""
        fail_streak = 0  # 连续失败计数
        while True:
            with self._state_lock:
                if not self._running:
                    break

            try:
                cmd, wait = self._cmd_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            with self._serial_lock:
                if not self._serial or not self._serial.is_open:
                    self._log("WARN", f"串口已断开，丢弃命令: {cmd}")
                    self._cmd_queue.task_done()
                    continue

            self._log("SEND", cmd)
            if not self._send_raw(cmd):
                fail_streak += 1
                self._log("WARN", f"命令发送失败 ({fail_streak}/5): {cmd}")
                if fail_streak >= 5:
                    self._log("ERROR", "连续 5 次发送失败，串口已断开")
                    with self._serial_lock:
                        try:
                            if self._serial:
                                self._serial.close()
                        except Exception:
                            pass
                        self._serial = None
                    with self._state_lock:
                        self._connected = False
                        self._running = False
                        self._port_name = ""
                    self._notify_status({"type": "disconnected"})
                    self._cmd_queue.task_done()
                    break
            else:
                fail_streak = 0  # 成功一次就重置

            if wait > 0:
                time.sleep(wait)
            self._cmd_queue.task_done()

    def wait_for_queue(self, timeout: float = 30.0):
        """等待命令队列清空"""
        try:
            start = time.time()
            while time.time() - start < timeout:
                if self._cmd_queue.empty():
                    return True
                time.sleep(0.1)
        except Exception:
            pass
        return False

    # ═══════════════════════════════════════════════════════════
    #  命令发送
    # ═══════════════════════════════════════════════════════════

    def _send_raw(self, cmd: str, wait_response: bool = True, timeout: float = 2.0) -> bool:
        """发送原始命令并等待响应（原子操作：写+读在同一锁内完成）"""
        with self._serial_lock:
            if not self._serial or not self._serial.is_open:
                self._log("ERROR", "串口未打开")
                return False

            try:
                full_cmd = cmd + self.CMD_TERMINATOR
                self._serial.write(full_cmd.encode("utf-8"))
                self._serial.flush()
            except (serial.SerialException, OSError) as e:
                self._log("ERROR", f"发送失败: {cmd}", str(e))
                return False

            if wait_response:
                return self._wait_response(timeout)
            return True

    def _wait_response(self, timeout: float = 2.0) -> bool:
        """等待 ok 响应（调用方必须持有 _serial_lock）

        先快速排空缓冲区中的 wait 噪音，再等待 ok 信号。
        """
        start = time.time()
        ok_received = False

        while time.time() - start < timeout:
            if not self._serial or not self._serial.is_open:
                return False

            try:
                waiting = self._serial.in_waiting
            except Exception:
                time.sleep(0.01)
                continue

            if waiting > 0:
                # 有数据时连续读取，不 sleep
                try:
                    raw = self._serial.readline()
                except Exception:
                    time.sleep(0.01)
                    continue

                try:
                    line = raw.decode("utf-8", errors="ignore").strip()
                except Exception:
                    continue

                if not line:
                    continue

                low = line.lower().strip()
                if low == "ok":
                    self._log("RECV", line)
                    ok_received = True
                    break

                if "unknown" in low:
                    self._log("WARN", f"未知命令响应: {line}")
                    return False

                # 不记录 wait，但打印其他有意义的信息
                if low not in ("wait",):
                    self._log("RECV", line)
            else:
                # 无数据时短暂休眠，避免 CPU 空转
                time.sleep(0.005)

        if ok_received:
            return True

        self._log("WARN", "等待响应超时")
        return False

    def send_command(self, cmd: str, wait: float = 0.15):
        """发送命令（加入队列）"""
        self._cmd_queue.put((cmd, wait))

    def send_command_sync(self, cmd: str, timeout: float = 2.0) -> bool:
        """同步发送命令并等待确认"""
        self._log("SEND", cmd)
        return self._send_raw(cmd, wait_response=True, timeout=timeout)

    # ═══════════════════════════════════════════════════════════
    #  高级操作
    # ═══════════════════════════════════════════════════════════

    def home(self):
        """回 Home"""
        self.send_command(self.CMD_HOME, wait=5.0)

    def emergency_stop(self):
        """急停"""
        self._send_raw(self.CMD_EMERGENCY_STOP, wait_response=False)
        self._log("WARN", "急停已触发!")

    def move_to(self, x: float, y: float, z: float, feedrate: int = 3000):
        """移动到绝对坐标"""
        cmd = f"G0 X{x:.1f} Y{y:.1f} Z{z:.1f} F{feedrate}"
        self.send_command(cmd)

    def move_relative(self, dx: float = 0, dy: float = 0, dz: float = 0, feedrate: int = 3000):
        """相对移动（G91 → 移动 → G90，严格顺序）"""
        self._send_raw(self.CMD_REL_MODE)
        cmd = f"G0 X{dx:.1f} Y{dy:.1f} Z{dz:.1f} F{feedrate}"
        self._send_raw(cmd)  # 同步发送，确保在 G90 之前执行
        self._send_raw(self.CMD_ABS_MODE)

    def set_origin(self):
        """将当前位置设为原点"""
        self.send_command(self.CMD_SET_ORIGIN)

    def calibrate_work_height(self, offset: float):
        """设置工作高度偏移"""
        self.work_height_offset = offset
        self._log("INFO", f"工作高度偏移设为: {offset} mm")

    def execute_gcode_line(self, line: str):
        """执行单行 G-code"""
        self.send_command(line.strip())

    def execute_gcode(self, gcode: str, line_delay: float = 0.05):
        """执行完整 G-code 程序（逐行发送）"""
        lines = [l.strip() for l in gcode.split('\n')
                 if l.strip() and not l.strip().startswith(';')]
        for line in lines:
            self.send_command(line, wait=line_delay)

    # ═══════════════════════════════════════════════════════════
    #  后台工作线程
    # ═══════════════════════════════════════════════════════════

    def _start_worker(self):
        """启动后台命令处理线程"""
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def _worker_loop(self):
        """后台工作循环：从队列取出命令并发送"""
        while self._running:
            try:
                cmd, wait = self._cmd_queue.get(timeout=0.5)
                self._log("SEND", cmd)
                self._send_raw(cmd)
                if wait > 0:
                    time.sleep(wait)
                self._cmd_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self._log("ERROR", f"工作线程错误", str(e))

    def wait_for_queue(self, timeout: float = 30.0):
        """等待命令队列清空"""
        try:
            start = time.time()
            while time.time() - start < timeout:
                if self._cmd_queue.empty():
                    return True
                time.sleep(0.1)
        except Exception:
            pass
        return False
