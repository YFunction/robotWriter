#!/usr/bin/env python3
"""
串口监视器 (Serial Monitor)
- 列出所有已连接的串口设备
- 连接指定串口，实时查看输出
- 通过键盘输入向串口发送数据

依赖: pyserial
安装: pip install pyserial
"""

import sys
import time
import threading
import signal
from typing import Optional, List, Dict

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("错误: 需要安装 pyserial 库")
    print("请运行: pip install pyserial")
    sys.exit(1)


# ─── ANSI 颜色码 ───────────────────────────────────────────
class Color:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    BG_RED = "\033[41m"


def list_serial_ports() -> List[Dict]:
    """列出所有可用串口，返回端口信息列表"""
    ports = serial.tools.list_ports.comports()
    result = []
    for i, port in enumerate(sorted(ports, key=lambda p: p.device)):
        info = {
            "index": i + 1,
            "device": port.device,
            "description": port.description,
            "hwid": port.hwid,
            "manufacturer": port.manufacturer,
            "serial_number": port.serial_number,
            "vid": port.vid,
            "pid": port.pid,
        }
        result.append(info)
    return result


def print_port_list(ports: List[Dict]):
    """打印格式化的串口列表"""
    if not ports:
        print(f"{Color.YELLOW}未发现任何串口设备。{Color.RESET}")
        print(f"{Color.DIM}请检查设备是否已连接，驱动是否正常。{Color.RESET}")
        return

    print(f"\n{Color.BOLD}{Color.CYAN}{'='*60}{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}  已发现的串口设备{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}{'='*60}{Color.RESET}\n")

    for p in ports:
        print(f"  {Color.GREEN}[{p['index']}]{Color.RESET} {Color.BOLD}{p['device']}{Color.RESET}")
        print(f"      描述: {p['description']}")
        if p['manufacturer']:
            print(f"      厂商: {p['manufacturer']}")
        if p['serial_number']:
            print(f"      序列号: {p['serial_number']}")
        print(f"      HWID: {p['hwid']}")
        print()

    print(f"{Color.CYAN}{'='*60}{Color.RESET}")


def get_user_port_choice(ports: List[Dict]) -> Optional[Dict]:
    """让用户选择要连接的串口"""
    if not ports:
        return None

    while True:
        try:
            choice = input(f"\n{Color.BOLD}请选择串口编号 (输入 0 退出): {Color.RESET}").strip()
            if choice == "0":
                return None
            idx = int(choice)
            if 1 <= idx <= len(ports):
                return ports[idx - 1]
            else:
                print(f"{Color.RED}无效选择，请输入 1-{len(ports)} 之间的数字。{Color.RESET}")
        except ValueError:
            print(f"{Color.RED}请输入有效的数字。{Color.RESET}")
        except (EOFError, KeyboardInterrupt):
            return None


def get_serial_config() -> Dict:
    """获取串口配置参数"""
    print(f"\n{Color.BOLD}{Color.CYAN}{'='*60}{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}  串口连接参数设置{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}{'='*60}{Color.RESET}\n")

    config = {}

    # 波特率
    baud_rates = [9600, 14400, 19200, 38400, 57600, 115200, 230400, 460800, 921600]
    print(f"{Color.DIM}常用波特率: {', '.join(str(b) for b in baud_rates)}{Color.RESET}")
    while True:
        baud_str = input(f"{Color.BOLD}波特率 (默认 115200): {Color.RESET}").strip()
        if baud_str == "":
            config["baudrate"] = 115200
            break
        try:
            config["baudrate"] = int(baud_str)
            if config["baudrate"] > 0:
                break
        except ValueError:
            pass
        print(f"{Color.RED}请输入有效的波特率数值。{Color.RESET}")

    # 数据位
    while True:
        ds = input(f"{Color.BOLD}数据位 [5/6/7/8] (默认 8): {Color.RESET}").strip()
        if ds == "":
            config["bytesize"] = serial.EIGHTBITS
            break
        mapping = {"5": serial.FIVEBITS, "6": serial.SIXBITS, "7": serial.SEVENBITS, "8": serial.EIGHTBITS}
        if ds in mapping:
            config["bytesize"] = mapping[ds]
            break
        print(f"{Color.RED}请输入 5, 6, 7, 8 中的一个。{Color.RESET}")

    # 停止位
    while True:
        sb = input(f"{Color.BOLD}停止位 [1/1.5/2] (默认 1): {Color.RESET}").strip()
        if sb == "":
            config["stopbits"] = serial.STOPBITS_ONE
            break
        mapping = {"1": serial.STOPBITS_ONE, "1.5": serial.STOPBITS_ONE_POINT_FIVE, "2": serial.STOPBITS_TWO}
        if sb in mapping:
            config["stopbits"] = mapping[sb]
            break
        print(f"{Color.RED}请输入 1, 1.5, 2 中的一个。{Color.RESET}")

    # 校验位
    while True:
        parity = input(f"{Color.BOLD}校验位 [N/E/O/M/S] N=无 E=偶 O=奇 M=标记 S=空格 (默认 N): {Color.RESET}").strip().upper()
        if parity == "" or parity == "N":
            config["parity"] = serial.PARITY_NONE
            break
        mapping = {"E": serial.PARITY_EVEN, "O": serial.PARITY_ODD, "M": serial.PARITY_MARK, "S": serial.PARITY_SPACE}
        if parity in mapping:
            config["parity"] = mapping[parity]
            break
        print(f"{Color.RED}请输入 N, E, O, M, S 中的一个。{Color.RESET}")

    # 流控
    while True:
        fc = input(f"{Color.BOLD}流控 [N/H/S] N=无 H=硬件(RTS/CTS) S=软件(XON/XOFF) (默认 N): {Color.RESET}").strip().upper()
        if fc == "" or fc == "N":
            config["xonxoff"] = False
            config["rtscts"] = False
            break
        if fc == "H":
            config["xonxoff"] = False
            config["rtscts"] = True
            break
        if fc == "S":
            config["xonxoff"] = True
            config["rtscts"] = False
            break
        print(f"{Color.RED}请输入 N, H, S 中的一个。{Color.RESET}")

    # 超时 (读取超时，秒)
    config["timeout"] = 0.1  # 非阻塞读取，方便线程循环

    return config


class SerialMonitor:
    """串口监视器：连接串口，读取输出，发送输入"""

    def __init__(self, port_info: Dict, config: Dict):
        self.port_info = port_info
        self.config = config
        self.ser: Optional[serial.Serial] = None
        self._running = False
        self._read_thread: Optional[threading.Thread] = None
        self._input_thread: Optional[threading.Thread] = None
        self._hex_mode = False
        self._show_timestamp = False
        self._append_newline = True  # 发送时自动添加换行

    # ── 连接 / 断开 ──────────────────────────────────────
    def connect(self) -> bool:
        """连接串口"""
        try:
            self.ser = serial.Serial(
                port=self.port_info["device"],
                baudrate=self.config["baudrate"],
                bytesize=self.config["bytesize"],
                parity=self.config["parity"],
                stopbits=self.config["stopbits"],
                timeout=self.config["timeout"],
                xonxoff=self.config.get("xonxoff", False),
                rtscts=self.config.get("rtscts", False),
            )
            print(f"\n{Color.GREEN}✓ 已连接到 {self.port_info['device']}{Color.RESET}")
            print(f"  波特率: {self.config['baudrate']} | "
                  f"数据位: {self._bitsize_name()} | "
                  f"停止位: {self._stopbits_name()} | "
                  f"校验: {self._parity_name()}")
            return True
        except serial.SerialException as e:
            print(f"\n{Color.RED}✗ 连接失败: {e}{Color.RESET}")
            return False
        except PermissionError as e:
            print(f"\n{Color.RED}✗ 权限不足: {e}{Color.RESET}")
            print(f"{Color.YELLOW}  提示: 尝试 sudo 运行，或将用户加入 dialout 组。{Color.RESET}")
            return False

    def disconnect(self):
        """断开串口连接"""
        self._running = False
        if self.ser and self.ser.is_open:
            self.ser.close()
            print(f"\n{Color.YELLOW}已断开串口连接。{Color.RESET}")

    # ── 运行 ────────────────────────────────────────────
    def run(self):
        """主循环：启动读取线程 + 处理键盘输入"""
        if not self.connect():
            return

        self._running = True

        # 启动串口读取线程
        self._read_thread = threading.Thread(target=self._serial_reader, daemon=True)
        self._read_thread.start()

        # 打印帮助信息
        self._print_help()

        # 主线程处理键盘输入
        try:
            self._keyboard_input_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self.disconnect()

    def _print_help(self):
        """打印快捷键帮助"""
        print(f"""
{Color.CYAN}{'='*60}{Color.RESET}
{Color.BOLD}  串口监视器 - 快捷键{Color.RESET}
{Color.CYAN}{'='*60}{Color.RESET}
  {Color.GREEN}Ctrl+H{Color.RESET}   切换十六进制显示模式
  {Color.GREEN}Ctrl+T{Color.RESET}   切换时间戳显示
  {Color.GREEN}Ctrl+N{Color.RESET}   切换发送时自动追加换行 (当前: {"开" if self._append_newline else "关"})
  {Color.GREEN}Ctrl+L{Color.RESET}   清屏
  {Color.GREEN}Ctrl+C{Color.RESET}   退出程序
{Color.CYAN}{'='*60}{Color.RESET}

{Color.DIM}等待串口数据... (直接输入文本即可发送){Color.RESET}
""")

    def _serial_reader(self):
        """后台线程：持续从串口读取数据并打印"""
        while self._running:
            try:
                if self.ser and self.ser.is_open:
                    data = self.ser.read(1)  # 逐字节读取
                    if data:
                        self._print_received(data)
                    # 继续读取缓冲区剩余数据
                    while self.ser.in_waiting > 0:
                        data = self.ser.read(self.ser.in_waiting)
                        self._print_received(data)
            except serial.SerialException as e:
                if self._running:
                    print(f"\n{Color.RED}串口读取错误: {e}{Color.RESET}")
                break
            except Exception as e:
                if self._running:
                    print(f"\n{Color.RED}未知错误: {e}{Color.RESET}")
                break
            time.sleep(0.001)

    def _print_received(self, data: bytes):
        """打印接收到的数据"""
        timestamp = ""
        if self._show_timestamp:
            timestamp = f"{Color.DIM}[{time.strftime('%H:%M:%S')}] {Color.RESET}"

        if self._hex_mode:
            hex_str = " ".join(f"{b:02X}" for b in data)
            print(f"{timestamp}{Color.CYAN}{hex_str}{Color.RESET}", end="")
            sys.stdout.flush()
        else:
            # 尝试解码为文本
            try:
                text = data.decode("utf-8", errors="replace")
                print(f"{timestamp}{text}", end="", flush=True)
            except Exception:
                # 无法解码时显示为十六进制
                hex_str = " ".join(f"{b:02X}" for b in data)
                print(f"{timestamp}{Color.CYAN}[{hex_str}]{Color.RESET}", end="")
                sys.stdout.flush()

    def _keyboard_input_loop(self):
        """主线程：读取键盘输入并发送到串口"""
        while self._running:
            try:
                user_input = input()
                if user_input == "":
                    continue
                self._handle_command(user_input)
            except EOFError:
                break
            except KeyboardInterrupt:
                break

    def _handle_command(self, text: str):
        """处理用户输入（识别控制命令或发送文本）"""
        # 控制命令
        if text == "\x08":  # Ctrl+H - 切换十六进制模式
            self._hex_mode = not self._hex_mode
            status = "开" if self._hex_mode else "关"
            print(f"{Color.YELLOW}[十六进制显示: {status}]{Color.RESET}")
            return

        if text == "\x14":  # Ctrl+T - 切换时间戳
            self._show_timestamp = not self._show_timestamp
            status = "开" if self._show_timestamp else "关"
            print(f"{Color.YELLOW}[时间戳显示: {status}]{Color.RESET}")
            return

        if text == "\x0E":  # Ctrl+N - 切换自动换行
            self._append_newline = not self._append_newline
            status = "开" if self._append_newline else "关"
            print(f"{Color.YELLOW}[发送自动换行: {status}]{Color.RESET}")
            return

        if text == "\x0C":  # Ctrl+L - 清屏
            print("\033[2J\033[H", end="")
            return

        # 特殊命令（以 : 开头）
        if text.startswith(":h") or text.startswith(":help"):
            self._print_help()
            return

        if text.startswith(":hex"):
            self._hex_mode = not self._hex_mode
            status = "开" if self._hex_mode else "关"
            print(f"{Color.YELLOW}[十六进制显示: {status}]{Color.RESET}")
            return

        if text.startswith(":ts"):
            self._show_timestamp = not self._show_timestamp
            status = "开" if self._show_timestamp else "关"
            print(f"{Color.YELLOW}[时间戳显示: {status}]{Color.RESET}")
            return

        if text.startswith(":nl"):
            self._append_newline = not self._append_newline
            status = "开" if self._append_newline else "关"
            print(f"{Color.YELLOW}[发送自动换行: {status}]{Color.RESET}")
            return

        if text.startswith(":cls"):
            print("\033[2J\033[H", end="")
            return

        if text.startswith(":q") or text.startswith(":quit"):
            self._running = False
            return

        if text.startswith(":port"):
            ports = list_serial_ports()
            print_port_list(ports)
            return

        # 发送十六进制数据 (格式: :x 48 65 6C 6C 6F)
        if text.startswith(":x "):
            try:
                hex_parts = text[3:].strip().split()
                data = bytes(int(h, 16) for h in hex_parts)
                self._send_data(data)
            except ValueError:
                print(f"{Color.RED}无效的十六进制格式。示例: :x 48 65 6C 6C 6F{Color.RESET}")
            return

        # 普通文本：发送到串口
        self._send_text(text)

    def _send_text(self, text: str):
        """发送文本到串口"""
        if not self.ser or not self.ser.is_open:
            print(f"{Color.RED}串口未连接。{Color.RESET}")
            return
        try:
            data = text.encode("utf-8")
            if self._append_newline:
                data += b"\r\n"
            self.ser.write(data)
            self.ser.flush()
            # 回显发送内容
            echo = text
            if self._append_newline:
                echo += "↵"
            print(f"{Color.DIM}[发送] {echo}{Color.RESET}")
        except serial.SerialException as e:
            print(f"{Color.RED}发送失败: {e}{Color.RESET}")

    def _send_data(self, data: bytes):
        """发送原始数据到串口"""
        if not self.ser or not self.ser.is_open:
            print(f"{Color.RED}串口未连接。{Color.RESET}")
            return
        try:
            self.ser.write(data)
            self.ser.flush()
            hex_str = " ".join(f"{b:02X}" for b in data)
            print(f"{Color.DIM}[发送] HEX: {hex_str}{Color.RESET}")
        except serial.SerialException as e:
            print(f"{Color.RED}发送失败: {e}{Color.RESET}")

    # ── 辅助方法 ─────────────────────────────────────────
    def _bitsize_name(self) -> str:
        mapping = {
            serial.FIVEBITS: "5", serial.SIXBITS: "6",
            serial.SEVENBITS: "7", serial.EIGHTBITS: "8",
        }
        return mapping.get(self.config["bytesize"], "?")

    def _stopbits_name(self) -> str:
        mapping = {
            serial.STOPBITS_ONE: "1", serial.STOPBITS_ONE_POINT_FIVE: "1.5",
            serial.STOPBITS_TWO: "2",
        }
        return mapping.get(self.config["stopbits"], "?")

    def _parity_name(self) -> str:
        mapping = {
            serial.PARITY_NONE: "无", serial.PARITY_EVEN: "偶",
            serial.PARITY_ODD: "奇", serial.PARITY_MARK: "标记",
            serial.PARITY_SPACE: "空格",
        }
        return mapping.get(self.config["parity"], "?")


# ─── 快速连接模式 (跳过交互) ──────────────────────────────────
def quick_connect(port: str, baudrate: int = 115200):
    """快速连接到指定串口（非交互模式）"""
    ports = list_serial_ports()
    device_names = [p["device"] for p in ports]

    if port not in device_names:
        print(f"{Color.RED}错误: 找不到串口 {port}{Color.RESET}")
        print(f"可用串口: {', '.join(device_names) if device_names else '无'}")
        sys.exit(1)

    port_info = next(p for p in ports if p["device"] == port)
    config = {
        "baudrate": baudrate,
        "bytesize": serial.EIGHTBITS,
        "stopbits": serial.STOPBITS_ONE,
        "parity": serial.PARITY_NONE,
        "timeout": 0.1,
        "xonxoff": False,
        "rtscts": False,
    }

    monitor = SerialMonitor(port_info, config)
    monitor.run()


# ─── 主入口 ──────────────────────────────────────────────────
def main():
    print(f"""
{Color.CYAN}{Color.BOLD}╔══════════════════════════════════════════════════════╗
║              串口监视器  Serial Monitor                ║
╚══════════════════════════════════════════════════════╝{Color.RESET}
""")

    # 处理命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] in ("-h", "--help"):
            print("用法:")
            print("  python serial_monitor.py                    # 交互模式")
            print("  python serial_monitor.py <端口> [波特率]     # 快速连接")
            print("  python serial_monitor.py --list             # 仅列出端口")
            print()
            print("示例:")
            print("  python serial_monitor.py /dev/ttyUSB0 115200")
            print("  python serial_monitor.py COM3 9600")
            return

        if sys.argv[1] in ("-l", "--list"):
            ports = list_serial_ports()
            print_port_list(ports)
            return

        # 快速连接模式
        port = sys.argv[1]
        baudrate = int(sys.argv[2]) if len(sys.argv) > 2 else 115200
        quick_connect(port, baudrate)
        return

    # ── 交互模式 ──
    # Step 1: 列出端口
    ports = list_serial_ports()
    print_port_list(ports)

    # 如果没找到端口，询问是否重试
    if not ports:
        while True:
            ans = input(f"\n{Color.BOLD}没有发现串口。重试扫描? (y/n): {Color.RESET}").strip().lower()
            if ans in ("n", "no", "q"):
                print("退出。")
                return
            if ans in ("y", "yes", ""):
                ports = list_serial_ports()
                print_port_list(ports)
                if ports:
                    break
            else:
                print(f"{Color.RED}请输入 y 或 n。{Color.RESET}")

    # Step 2: 选择端口
    port_info = get_user_port_choice(ports)
    if port_info is None:
        print("退出。")
        return

    # Step 3: 配置参数
    config = get_serial_config()

    # Step 4: 连接并运行
    monitor = SerialMonitor(port_info, config)
    monitor.run()


if __name__ == "__main__":
    main()
