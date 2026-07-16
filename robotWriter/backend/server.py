"""
server.py — robotWriter 统一后端 API 服务

整合三大功能的 FastAPI 服务器：
1. 人脸照片 → 素描 → G-code  (/api/face/*)
2. 书法图片 → LSTM+RL → G-code  (/api/calligraphy/*)
3. 手写板实时采集 → G-code → 机械臂  (/api/handwriting/*)

共享: 机器人控制 (/api/robot/*)、G-code 工具 (/api/gcode/*)
实时: WebSocket (/ws) 推送日志、状态、笔迹数据
"""

import os
import sys
import re
import json
import glob
import time
import asyncio
import threading
import base64
from io import BytesIO
from typing import Optional, List, Dict, Any
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

try:
    import cv2
    import numpy as np
    HAS_CAMERA = True
except ImportError:
    HAS_CAMERA = False

# 确保能导入 robotWriter 包
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from core.data_models import Point, Stroke, LogEntry, PipelineResult
from core.robot_controller import RobotController
from core.gcode_utils import GCodeGenerator, GCodeParser
from core.config import AppConfig, get_config, set_config

from pipelines.handwriting_pipeline import HandwritingPipeline

try:
    from pipelines.face_pipeline import FacePipeline
except ImportError as e:
    FacePipeline = None
    print(f"[robotWriter] 人脸流水线不可用: {e}")

try:
    from pipelines.calligraphy_pipeline import CalligraphyPipeline
except ImportError as e:
    CalligraphyPipeline = None
    print(f"[robotWriter] 书法流水线不可用: {e}")

try:
    from pipelines.text_pipeline import TextPipeline
except ImportError as e:
    TextPipeline = None
    print(f"[robotWriter] 文字流水线不可用: {e}")

try:
    from pipelines.poems_data import POEMS, get_poems_by_category, get_categories, search_poems, get_poem_by_index
except ImportError as e:
    POEMS = []
    print(f"[robotWriter] 诗词数据库不可用: {e}")

# ═══════════════════════════════════════════════════════════════
#  应用初始化
# ═══════════════════════════════════════════════════════════════

config = get_config()
app = FastAPI(
    title="robotWriter — 统一书法机器人平台",
    version="3.0.0",
    description="人脸素描 / 书法轨迹 / 手写板 — 三大模式统一控制 DexArm 机械臂",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
FRONTEND_DIR = os.path.join(PACKAGE_DIR, "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# ═══════════════════════════════════════════════════════════════
#  全局状态
# ═══════════════════════════════════════════════════════════════

# 机器人
robot = RobotController()

# 流水线实例（可选依赖缺失时跳过）
face_pipeline = FacePipeline() if FacePipeline else None
calligraphy_pipeline = CalligraphyPipeline() if CalligraphyPipeline else None
text_pipeline = TextPipeline() if TextPipeline else None
handwriting = HandwritingPipeline(canvas_width=800, canvas_height=800)
handwriting.robot = robot
handwriting.gcode_gen = GCodeGenerator()

# 应用状态
app_state = {
    # 人脸流水线
    "face_last_sketch": None,     # 最近生成的素描图 bytes

    # 书法流水线
    "calli_running": False,
    "calli_progress": "",
    "calli_result": None,

    # 诗词/文字生成流水线（异步）
    "poem_running": False,
    "poem_result": None,
    "text_running": False,
    "text_result": None,

    # 手写
    "streaming_enabled": False,
    "calibrated": False,
    "current_z": 0.0,
    "work_height": 0.0,
}

# WebSocket 连接池
ws_clients: List[WebSocket] = []
_ws_lock = threading.Lock()
_main_loop: asyncio.AbstractEventLoop = None

# 日志存储
_recent_logs: List[dict] = []
_logs_lock = threading.Lock()
_MAX_LOG = 200

# 日志批量缓冲（避免高频单条广播压垮 WebSocket）
_log_batch: List[dict] = []
_log_batch_lock = threading.Lock()
_LOG_BATCH_INTERVAL = 0.15  # 批量发送间隔（秒）
_log_batch_running = True

# ═══════════════════════════════════════════════════════════════
#  WebSocket 广播和日志
# ═══════════════════════════════════════════════════════════════

async def _safe_send(ws: WebSocket, data: str):
    try:
        await ws.send_text(data)
    except Exception:
        pass  # 单次失败不踢客户端，下次重试


def _broadcast(data: str):
    """线程安全广播"""
    if _main_loop is None:
        return
    with _ws_lock:
        clients = list(ws_clients)
    if not clients:
        return
    for ws in clients:
        asyncio.run_coroutine_threadsafe(_safe_send(ws, data), _main_loop)


def _flush_log_batch():
    """将缓冲的日志批量发送到前端"""
    global _log_batch_running, _log_batch
    flush_count = 0
    print(f"[log-flusher] 批量日志线程已启动，间隔 {_LOG_BATCH_INTERVAL}s")
    while _log_batch_running:
        time.sleep(_LOG_BATCH_INTERVAL)
        with _log_batch_lock:
            if not _log_batch:
                continue
            batch = _log_batch
            _log_batch = []
        # 批量发送：一条 WebSocket 消息包含多条日志
        try:
            payload = json.dumps({"type": "log_batch", "data": batch})
            _broadcast(payload)
            flush_count += 1
            if flush_count % 20 == 0:  # 每 20 次（3 秒）才打印一次
                print(f"[log-flusher] 已发送 {flush_count} 批, 当前 {len(batch)} 条, 客户端数: {len(ws_clients)}")
        except Exception as e:
            print(f"[log-flusher] 批量发送失败: {e}")


def on_robot_log(entry: LogEntry):
    """机器人日志回调 — 加入批量缓冲，由后台线程统一发送"""
    data = entry.to_dict()
    with _logs_lock:
        _recent_logs.append(data)
        if len(_recent_logs) > _MAX_LOG:
            _recent_logs.pop(0)
    ts = time.strftime('%H:%M:%S', time.localtime(entry.timestamp))
    msg = f"[{ts}] [{entry.level}] {entry.message}"
    print(msg)  # 不强制 flush，减少串口 I/O 争抢
    # 放入批量缓冲，由后台线程统一发送
    with _log_batch_lock:
        _log_batch.append(data)


def on_robot_status(status: dict):
    """机器人状态回调"""
    _broadcast(json.dumps({"type": "status", "data": status}))


def on_handwriting_gcode(gcode: str):
    """手写 G-code 更新回调"""
    _broadcast(json.dumps({"type": "gcode_update", "data": {"gcode": gcode}}))


# 注册回调
robot.on_log(on_robot_log)
robot.on_status(on_robot_status)
handwriting.on_gcode_update(on_handwriting_gcode)


# ═══════════════════════════════════════════════════════════════
#  摄像头管理器
# ═══════════════════════════════════════════════════════════════

class CameraManager:
    """后台线程持续抓取摄像头帧 — 自动发现设备，断线自动重连

    改进要点：
    - 采集线程只负责 cap.read() + flip，不做编码（减轻 CPU 压力）
    - 断线后自动尝试重连（先原设备、再扫描新设备），不死
    - JPEG 编码在 get_frame_jpeg() 中按需执行
    - 拍照接口直接用 BGR 帧，不再走 JPEG→解码→PNG 的弯路
    """

    def __init__(self):
        self.device_path = ""
        self.cap = None
        self._frame = None          # BGR numpy array, 最新帧（采集线程写入，不做 copy）
        self._frame_ts = 0.0        # 最后一帧的时间戳
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._width = 320
        self._height = 240
        self._quality = 40          # JPEG 质量（1-100，越低越快）

    @property
    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    @property
    def device_id(self) -> int:
        try:
            return int(self.device_path.replace("/dev/video", ""))
        except Exception:
            return -1

    @property
    def frame_size(self) -> tuple:
        """当前帧尺寸 (width, height)，用于黑帧生成等"""
        return (self._width, self._height)

    @staticmethod
    def _discover_devices():
        """动态发现所有 video 设备"""
        return sorted(glob.glob("/dev/video*"), key=lambda x: int(x.replace("/dev/video", "")))

    @staticmethod
    def _try_device(dev_path, retries=5):
        """尝试打开一个设备，成功返回 VideoCapture，失败返回 None。
        某些摄像头需要预热几帧才能正常读取，所以会重试 read()。
        """
        # 方式1: 默认后端
        try:
            cap = cv2.VideoCapture(dev_path)
            if cap.isOpened():
                for _ in range(retries):
                    ret, _ = cap.read()
                    if ret:
                        return cap
                    time.sleep(0.1)
                cap.release()
        except Exception as e:
            print(f"[Camera] {dev_path} 默认后端异常: {e}")

        # 方式2: 强制 V4L2 后端
        try:
            cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
            if cap.isOpened():
                for _ in range(retries):
                    ret, _ = cap.read()
                    if ret:
                        return cap
                    time.sleep(0.1)
                cap.release()
        except Exception as e:
            print(f"[Camera] {dev_path} V4L2 后端异常: {e}")

        print(f"[Camera] {dev_path} 无法读取画面（已重试 {retries} 次）")
        return None

    def _configure_device(self):
        """设置设备参数：小分辨率、高帧率、最小缓冲区"""
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════
    #  启动 / 停止
    # ═══════════════════════════════════════════════════════════

    def start(self):
        if self._running:
            return
        if not HAS_CAMERA:
            print("[Camera] cv2 未安装，摄像头不可用")
            return

        devices = self._discover_devices()
        if not devices:
            print("[Camera] 未发现任何 /dev/video* 设备")
            return

        print(f"[Camera] 发现 {len(devices)} 个设备: {', '.join(devices)}")

        for dev in devices:
            cap = self._try_device(dev)
            if cap is not None:
                self.cap = cap
                self.device_path = dev
                break

        if not self.cap:
            print("[Camera] 所有设备均无法读取画面")
            return

        self._configure_device()

        # 记录实际分辨率
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w > 0 and h > 0:
            self._width, self._height = w, h

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="camera-capture")
        self._thread.start()
        print(f"[Camera] {self.device_path} 已启动 ({self._width}×{self._height})")

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.device_path = ""
        with self._lock:
            self._frame = None
        print("[Camera] 摄像头已释放")

    # ═══════════════════════════════════════════════════════════
    #  自动重连
    # ═══════════════════════════════════════════════════════════

    def _try_reconnect(self) -> bool:
        """尝试重新连接摄像头，成功返回 True。
        策略：先重试原设备路径，失败则扫描所有 /dev/video* 设备。
        """
        # 优先尝试原来的设备路径
        if self.device_path:
            cap = self._try_device(self.device_path)
            if cap is not None:
                self.cap = cap
                self._configure_device()
                print(f"[Camera] {self.device_path} 重连成功")
                return True
            print(f"[Camera] {self.device_path} 重连失败，扫描其他设备...")

        # 扫描所有可用设备
        devices = self._discover_devices()
        for dev in devices:
            cap = self._try_device(dev)
            if cap is not None:
                self.cap = cap
                self.device_path = dev
                self._configure_device()
                print(f"[Camera] 新设备 {dev} 连接成功")
                return True

        return False

    # ═══════════════════════════════════════════════════════════
    #  采集循环
    # ═══════════════════════════════════════════════════════════

    def _capture_loop(self):
        """后台采集线程：只负责 cap.read() + flip，不做编码。
        断线自动重连，永不退出（直到 stop() 被调用）。
        """
        fail_count = 0
        MAX_CONSECUTIVE_FAIL = 30       # 连续失败阈值
        RECONNECT_INTERVAL = 2.0        # 重连间隔（秒）

        while self._running:
            # ── 设备不可用 → 尝试重连 ──
            if not self.cap or not self.cap.isOpened():
                if self._try_reconnect():
                    fail_count = 0
                    continue
                time.sleep(RECONNECT_INTERVAL)
                continue

            # ── 读取一帧 ──
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count >= MAX_CONSECUTIVE_FAIL:
                    print(f"[Camera] {self.device_path} 连续 {fail_count} 次读取失败，释放设备准备重连...")
                    if self.cap:
                        self.cap.release()
                    self.cap = None
                    fail_count = 0
                time.sleep(0.05)
                continue

            fail_count = 0
            frame = cv2.flip(frame, 1)

            # 存入最新帧（不 copy — 采集线程是唯一写入者，GIL 保证引用安全）
            with self._lock:
                self._frame = frame
                self._frame_ts = time.time()

            time.sleep(0.02)  # ~30 FPS（实际帧率取决于摄像头）

    # ═══════════════════════════════════════════════════════════
    #  对外接口
    # ═══════════════════════════════════════════════════════════

    def get_frame_jpeg(self):
        """获取 JPEG 编码帧字节（按需编码，调用方负责缓存）。
        摄像头断线时返回 None。
        """
        with self._lock:
            frame = self._frame
        if frame is None:
            return None
        # 编码在锁外执行，不阻塞采集线程
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        return jpeg.tobytes()

    def get_frame_bgr(self):
        """获取 BGR 帧副本（线程安全）"""
        with self._lock:
            frame = self._frame
        return frame.copy() if frame is not None else None


camera = CameraManager()


def generate_mjpeg_stream():
    """MJPEG 流生成器 — 按需编码。摄像头断线时发送提示占位图。"""
    boundary = b"--frame\r\n"
    placeholder_cache = None

    while True:
        frame = camera.get_frame_jpeg()
        if frame is None:
            # 摄像头不可用 → 生成「摄像头不可用」提示图
            if placeholder_cache is None:
                w, h = camera.frame_size
                w, h = max(w, 320), max(h, 240)
                placeholder = np.zeros((h, w, 3), dtype=np.uint8)
                # 在图上绘制提示文字
                cv2.putText(placeholder, "Camera Offline", (w//2 - 100, h//2 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 1)
                cv2.putText(placeholder, "check device connection", (w//2 - 130, h//2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
                _, jpeg = cv2.imencode('.jpg', placeholder, [cv2.IMWRITE_JPEG_QUALITY, 60])
                placeholder_cache = jpeg.tobytes()
            frame = placeholder_cache
        yield boundary
        yield b"Content-Type: image/jpeg\r\n"
        yield f"Content-Length: {len(frame)}\r\n\r\n".encode()
        yield frame
        yield b"\r\n"
        time.sleep(0.5)  # 断线时降低刷新率


# ═══════════════════════════════════════════════════════════════
#  启动 / 关闭
# ═══════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup_event():
    global _main_loop, _log_batch_running
    _main_loop = asyncio.get_running_loop()
    print(f"[robotWriter] 服务器启动，事件循环已捕获")
    # 启动日志批量刷新线程
    _log_batch_running = True
    threading.Thread(target=_flush_log_batch, daemon=True, name="log-flusher").start()
    os.makedirs(config.upload_dir, exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)
    if HAS_CAMERA:
        camera.start()


@app.on_event("shutdown")
async def shutdown_event():
    global _log_batch_running
    _log_batch_running = False
    if robot.is_connected:
        robot.disconnect()
    camera.stop()
    print("[robotWriter] 服务器关闭")


# ═══════════════════════════════════════════════════════════════
#  根路径
# ═══════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    """前端入口"""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "robotWriter API Server", "version": "3.0.0"}


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "ok",
        "version": "3.0.0",
        "robot_connected": robot.is_connected,
        "calligraphy_available": calligraphy_pipeline.is_available if calligraphy_pipeline else False,
        "face_available": face_pipeline.is_available if face_pipeline else False,
        "text_available": text_pipeline.is_available if text_pipeline else False,
        "poems_count": len(POEMS),
        "camera": camera.is_opened,
    }


# ═══════════════════════════════════════════════════════════════
#  摄像头 API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/camera/stream")
async def camera_stream():
    """MJPEG 实时视频流。摄像头不可用时返回占位图流而非 503。"""
    if not camera.is_opened:
        camera.start()
    # 不检查 is_opened — 即使摄像头不可用，也返回占位流
    return StreamingResponse(
        generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache", "Expires": "0"},
    )


@app.post("/api/camera/capture")
async def camera_capture():
    """抓拍当前帧，返回 base64 PNG"""
    if not camera.is_opened:
        camera.start()
    if not camera.is_opened:
        return {"success": False, "message": "摄像头不可用，请检查设备连接"}

    # 直接取 BGR 帧编码为 PNG（不再走 JPEG→解码→PNG 的弯路）
    frame_bgr = camera.get_frame_bgr()
    if frame_bgr is None:
        return {"success": False, "message": "摄像头无画面信号"}

    _, png_buf = cv2.imencode('.png', frame_bgr)
    img_b64 = base64.b64encode(png_buf.tobytes()).decode('utf-8')
    return {"success": True, "image": img_b64, "message": "拍照成功"}


@app.get("/api/camera/status")
async def camera_status():
    """摄像头状态（含设备诊断信息）"""
    devices = glob.glob("/dev/video*")
    device_info = []
    for d in sorted(devices):
        info = {"path": d, "exists": os.path.exists(d)}
        # 检查权限
        try:
            info["readable"] = os.access(d, os.R_OK)
            info["writable"] = os.access(d, os.W_OK)
        except Exception:
            info["readable"] = False
            info["writable"] = False
        # 尝试用 v4l2-ctl 获取设备名
        try:
            import subprocess
            r = subprocess.run(["v4l2-ctl", "-d", d, "--all"], capture_output=True, text=True, timeout=2)
            for line in r.stdout.split('\n'):
                if 'Driver name' in line:
                    info["driver"] = line.split(':')[-1].strip()
                if 'Card type' in line:
                    info["card"] = line.split(':')[-1].strip()
        except Exception:
            pass
        device_info.append(info)

    return {
        "available": HAS_CAMERA,
        "opened": camera.is_opened,
        "device": camera.device_id,
        "device_path": camera.device_path,
        "frame_available": camera.get_frame_bgr() is not None,
        "devices_found": device_info,
    }


@app.post("/api/camera/restart")
async def camera_restart():
    """重新检测并启动摄像头"""
    camera.stop()
    camera.start()
    return {"success": True, "opened": camera.is_opened, "device": camera.device_id}


# ═══════════════════════════════════════════════════════════════
#  人脸流水线 API (/api/face/*)
# ═══════════════════════════════════════════════════════════════

@app.post("/api/face/upload")
async def face_upload(file: UploadFile = File(...), bg_removal: bool = Form(False)):
    """上传人脸照片 → 完整流水线（素描 + G-code），可选背景替换"""
    if face_pipeline is None:
        raise HTTPException(status_code=503, detail="人脸流水线不可用：缺少 cv2/numpy/mediapipe 依赖")
    image_data = await file.read()
    if not image_data:
        raise HTTPException(status_code=400, detail="文件为空")

    result = face_pipeline.run_full_pipeline(image_data, bg_removal=bg_removal)
    return result.to_dict()


@app.post("/api/face/sketch")
async def face_sketch(file: UploadFile = File(...), bg_removal: bool = Form(False)):
    """上传人脸照片 → 仅生成素描，可选背景替换"""
    if face_pipeline is None:
        raise HTTPException(status_code=503, detail="人脸流水线不可用：缺少 cv2/numpy/mediapipe 依赖")
    image_data = await file.read()
    if not image_data:
        raise HTTPException(status_code=400, detail="文件为空")

    result = face_pipeline.process_image_to_sketch(image_data, bg_removal=bg_removal)
    if result.success:
        app_state["face_last_sketch"] = result.intermediate_images.get('sketch')

    resp = {
        "success": result.success,
        "message": result.message,
        "sketch_image": result.preview_image and base64.b64encode(result.preview_image).decode('utf-8'),
    }
    # 返回背景替换后的人脸图（供前端预览）
    face_bytes = result.intermediate_images.get('face')
    if face_bytes:
        resp["face_image"] = base64.b64encode(face_bytes).decode('utf-8')
    return resp


@app.post("/api/face/gcode")
async def face_gcode(data: dict):
    """用最近生成的素描生成 G-code，或传入 sketch_base64"""
    if face_pipeline is None:
        raise HTTPException(status_code=503, detail="人脸流水线不可用：缺少 cv2/numpy/mediapipe 依赖")
    sketch_b64 = data.get("sketch_image", "")
    params = data.get("params", {})

    if sketch_b64:
        sketch_bytes = base64.b64decode(sketch_b64)
    elif app_state["face_last_sketch"]:
        sketch_bytes = app_state["face_last_sketch"]
    else:
        raise HTTPException(status_code=400, detail="没有可用的素描图，请先上传图片生成素描")

    result = face_pipeline.sketch_to_gcode(sketch_bytes, params)
    return result.to_dict()


# ═══════════════════════════════════════════════════════════════
#  书法流水线 API (/api/calligraphy/*)
# ═══════════════════════════════════════════════════════════════

@app.post("/api/calligraphy/run")
async def calligraphy_run(data: dict):
    """运行书法流水线：图片路径 → G-code
    
    可选参数 (data):
        image_path:     输入图片路径 (必填)
        alpha:          缩放因子, 默认 0.04
        tool:           笔刷类型: brush|ellipse|marker
        merge_threshold: 笔画合并距离阈值(mm), 默认 15.0
        auto_fit:       自动适配工作区域, 默认 true
    """
    if calligraphy_pipeline is None:
        raise HTTPException(status_code=503, detail="书法流水线不可用：缺少 write/.venv 环境")
    image_path = data.get("image_path", "")
    if not image_path or not os.path.exists(image_path):
        raise HTTPException(status_code=400, detail=f"图片路径无效: {image_path}")

    if app_state["calli_running"]:
        raise HTTPException(status_code=400, detail="流水线正在运行中")

    # ── 动态覆盖配置参数 ──
    if "alpha" in data:
        calligraphy_pipeline.config.alpha = float(data["alpha"])
    if "tool" in data:
        calligraphy_pipeline.config.tool = str(data["tool"])
    if "merge_threshold" in data:
        calligraphy_pipeline.config.merge_threshold = float(data["merge_threshold"])
    if "auto_fit" in data:
        calligraphy_pipeline.config.auto_fit = bool(data["auto_fit"])

    app_state["calli_running"] = True
    app_state["calli_progress"] = "启动流水线..."

    try:
        # 在后台线程运行流水线
        def run():
            try:
                result = calligraphy_pipeline.run_full_pipeline(image_path)
                app_state["calli_result"] = result.to_dict()
                app_state["calli_progress"] = "完成" if result.success else f"失败: {result.message}"
                _broadcast(json.dumps({
                    "type": "calli_complete",
                    "data": result.to_dict(),
                }))
            except Exception as e:
                app_state["calli_result"] = {"success": False, "message": str(e)}
                app_state["calli_progress"] = f"错误: {str(e)}"
                _broadcast(json.dumps({
                    "type": "calli_error",
                    "data": {"error": str(e)},
                }))
            finally:
                app_state["calli_running"] = False

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        return {"success": True, "message": "流水线已启动"}

    except Exception as e:
        app_state["calli_running"] = False
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/calligraphy/status")
async def calligraphy_status():
    """查询书法流水线状态"""
    return {
        "running": app_state["calli_running"],
        "progress": app_state["calli_progress"],
        "result": app_state["calli_result"],
    }


@app.post("/api/calligraphy/upload")
async def calligraphy_upload(file: UploadFile = File(...)):
    """上传书法图片"""
    upload_dir = config.upload_dir
    os.makedirs(upload_dir, exist_ok=True)

    file_path = os.path.join(upload_dir, f"calli_{int(time.time())}_{file.filename}")
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    return {"success": True, "image_path": file_path, "filename": file.filename}


# ═══════════════════════════════════════════════════════════════
#  手写 API (/api/handwriting/*)
# ═══════════════════════════════════════════════════════════════

@app.get("/api/handwriting/state")
async def handwriting_state():
    """获取手写画布状态"""
    return handwriting.get_state()


@app.post("/api/handwriting/clear")
async def handwriting_clear():
    """清空画布"""
    handwriting.clear()
    _broadcast(json.dumps({"type": "canvas_clear"}))
    return {"success": True}


@app.post("/api/handwriting/undo")
async def handwriting_undo():
    """撤销最后一笔"""
    handwriting.undo()
    _broadcast(json.dumps({
        "type": "canvas_update",
        "data": handwriting.get_state(),
    }))
    return {"success": True, "stroke_count": len(handwriting.strokes)}


@app.post("/api/handwriting/streaming/toggle")
async def handwriting_streaming_toggle(data: dict):
    """开关实时流式传输"""
    enabled = data.get("enabled", False)
    handwriting.streaming_enabled = enabled
    app_state["streaming_enabled"] = enabled
    _broadcast(json.dumps({
        "type": "streaming_toggle",
        "data": {"enabled": enabled},
    }))
    return {"success": True, "streaming_enabled": enabled}


@app.post("/api/handwriting/generate")
async def handwriting_generate():
    """生成当前画布的 G-code"""
    gcode = handwriting.generate_gcode()
    return {"success": True, "gcode": gcode}


# ═══════════════════════════════════════════════════════════════
#  机器人控制 API (/api/robot/*)
# ═══════════════════════════════════════════════════════════════

@app.get("/api/robot/ports")
async def robot_list_ports():
    """列出可用串口"""
    ports = RobotController.list_ports()
    return {"ports": ports}


@app.post("/api/robot/connect")
async def robot_connect(data: dict):
    """连接机械臂"""
    port = data.get("port", "")
    if not port:
        raise HTTPException(status_code=400, detail="缺少 port 参数")
    success = robot.connect(port)
    return {"success": success, "port": port if success else None}


@app.post("/api/robot/disconnect")
async def robot_disconnect():
    """断开连接"""
    robot.disconnect()
    return {"success": True}


@app.get("/api/robot/status")
async def robot_status():
    """获取机械臂状态"""
    return {
        "connected": robot.is_connected,
        "port": robot.port_name,
        "streaming": app_state["streaming_enabled"],
        "calibrated": app_state["calibrated"],
        "work_height": handwriting.gcode_gen.work_height,
    }


@app.post("/api/robot/home")
async def robot_home():
    """回 Home"""
    if not robot.is_connected:
        raise HTTPException(status_code=400, detail="机械臂未连接")
    robot.home()
    return {"success": True}


@app.post("/api/robot/estop")
async def robot_estop():
    """紧急停止"""
    if not robot.is_connected:
        raise HTTPException(status_code=400, detail="机械臂未连接")
    robot.emergency_stop()
    return {"success": True}


@app.post("/api/robot/move")
async def robot_move(data: dict):
    """相对移动"""
    if not robot.is_connected:
        raise HTTPException(status_code=400, detail="机械臂未连接")
    dx = data.get("dx", 0)
    dy = data.get("dy", 0)
    dz = data.get("dz", 0)
    feed = data.get("feed", 3000)
    robot.move_relative(dx=dx, dy=dy, dz=dz, feedrate=feed)
    app_state["current_z"] += dz
    return {"success": True, "current_z": app_state["current_z"]}


@app.post("/api/robot/set-origin")
async def robot_set_origin():
    """设定工作原点"""
    if not robot.is_connected:
        raise HTTPException(status_code=400, detail="机械臂未连接")
    robot.set_origin()
    app_state["current_z"] = 0.0
    app_state["calibrated"] = True
    return {"success": True, "current_z": 0.0}


@app.post("/api/robot/work-height")
async def robot_set_work_height(data: dict):
    """设置工作高度偏移"""
    height = data.get("height", 0.0)
    robot.work_height_offset = height
    handwriting.gcode_gen.work_height = height
    app_state["work_height"] = height
    return {"success": True, "work_height": height}


@app.post("/api/robot/execute-gcode")
async def robot_execute_gcode(data: dict):
    """执行 G-code（逐行发送到机械臂），自动应用 X/Y 原点偏移"""
    if not robot.is_connected:
        raise HTTPException(status_code=400, detail="机械臂未连接")
    gcode = data.get("gcode", "")
    line_delay = data.get("line_delay", 0.05)
    if not gcode:
        raise HTTPException(status_code=400, detail="缺少 gcode")

    # 应用原点偏移：修改所有 G0/G1 命令中的 X/Y 坐标
    ox = handwriting.gcode_gen.origin_x
    oy = handwriting.gcode_gen.origin_y
    if ox != 0.0 or oy != 0.0:
        import re
        def _offset_coord(m):
            axis = m.group(1)
            val = float(m.group(2))
            if axis == 'X':
                return f'X{val + ox:.3f}'
            elif axis == 'Y':
                return f'Y{val + oy:.3f}'
            return m.group(0)
        gcode = re.sub(r'([XY])(-?\d+\.?\d*)', _offset_coord, gcode)

    robot.execute_gcode(gcode, line_delay=line_delay)
    return {"success": True, "origin_offset": {"x": ox, "y": oy}}


@app.post("/api/robot/send-command")
async def robot_send_command(data: dict):
    """发送单条 GCode 指令（同步等待响应）"""
    if not robot.is_connected:
        raise HTTPException(status_code=400, detail="机械臂未连接")
    cmd = data.get("command", "").strip()
    if not cmd:
        raise HTTPException(status_code=400, detail="缺少 command")
    success = robot.send_command_sync(cmd)
    return {"success": success, "command": cmd}


# ═══════════════════════════════════════════════════════════════
#  诗词库 API (/api/poems/*)
# ═══════════════════════════════════════════════════════════════

@app.get("/api/poems/list")
async def poems_list(category: str = None, search: str = None, page: int = 1, page_size: int = 50):
    """获取诗词列表（支持分类筛选和搜索）"""
    if search:
        poems = search_poems(search)
    elif category:
        poems = get_poems_by_category(category)
    else:
        poems = list(POEMS)

    total = len(poems)
    start = (page - 1) * page_size
    end = start + page_size
    page_poems = poems[start:end]

    # 返回不带 content 的摘要列表（减少传输量）
    items = []
    for i, p in enumerate(page_poems):
        idx = POEMS.index(p)  # 原始索引
        items.append({
            "id": idx,
            "title": p["title"],
            "author": p["author"],
            "dynasty": p["dynasty"],
            "category": p["category"],
            "first_line": p["content"].split('\n')[0],
            "line_count": len(p["content"].split('\n')),
        })

    categories = get_categories()
    return {
        "success": True,
        "poems": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "categories": categories,
    }


@app.get("/api/poems/status")
async def poems_status():
    """查询诗词生成状态"""
    return {
        "running": app_state["poem_running"],
        "result": app_state["poem_result"],
    }


@app.get("/api/poems/{poem_id}")
async def poems_detail(poem_id: int):
    """获取单首诗词详情"""
    poem = get_poem_by_index(poem_id)
    if poem is None:
        raise HTTPException(status_code=404, detail=f"诗词 #{poem_id} 不存在")
    return {"success": True, "poem": poem}


@app.get("/api/poems/{poem_id}/preview")
async def poems_preview(poem_id: int, font: str = "", size: int = 400):
    """生成诗词渲染预览 PNG"""
    import sys
    print(f"[poems_preview] poem_id={poem_id}, font={font!r}, size={size}", flush=True)
    poem = get_poem_by_index(poem_id)
    if poem is None:
        print(f"[poems_preview] 诗词 #{poem_id} 不存在", flush=True)
        raise HTTPException(status_code=404, detail=f"诗词 #{poem_id} 不存在")
    if text_pipeline is None:
        print(f"[poems_preview] text_pipeline 为 None", flush=True)
        raise HTTPException(status_code=503, detail="文字流水线不可用")
    if not font:
        fonts = text_pipeline.get_fonts()
        if fonts:
            font = fonts[0]["filename"]
            print(f"[poems_preview] 未指定字体，使用默认: {font}", flush=True)
        else:
            print(f"[poems_preview] 没有可用字体", flush=True)
            raise HTTPException(status_code=503, detail="没有可用字体")

    font_path = os.path.join(text_pipeline.ttf_dir, font)
    print(f"[poems_preview] font_path={font_path}, exists={os.path.exists(font_path)}", flush=True)
    if not os.path.exists(font_path):
        raise HTTPException(status_code=404, detail=f"字体不存在: {font}")

    # 取内容文字（去掉换行符，逐字处理）
    content_text = poem["content"].replace('\n', '')
    chars = list(content_text)
    print(f"[poems_preview] 文字 ({len(chars)}字): {content_text[:30]}", flush=True)

    try:
        char_images = []
        chars_bboxes = []
        for ch in chars:
            if ch.strip():
                img, bbox = text_pipeline._render_single_char(ch, font_path)
                char_images.append(img)
                chars_bboxes.append(bbox)

        layout = text_pipeline._calc_fan_layout(chars_bboxes)
        b64 = text_pipeline._render_multi_preview(char_images, layout)
    except Exception as e:
        import traceback
        print(f"[poems_preview] 多字预览异常:", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"渲染异常: {e}")

    print(f"[poems_preview] b64={'OK' if b64 else 'None'} (len={len(b64) if b64 else 0})", flush=True)
    if b64 is None:
        raise HTTPException(status_code=500, detail=f"渲染预览失败，字体: {font}, 内容: {content_text[:30]}...")
    return {"success": True, "image": b64}


@app.post("/api/poems/generate")
async def poems_generate(data: dict):
    """选中诗词 → 异步生成 G-code（后台线程，WebSocket 推送进度）"""
    if text_pipeline is None:
        raise HTTPException(status_code=503, detail="文字流水线不可用：缺少 Pillow 依赖")

    poem_id = data.get("poem_id", -1)
    font_filename = data.get("font", "")
    params = data.get("params", {})

    poem = get_poem_by_index(poem_id)
    if poem is None:
        raise HTTPException(status_code=404, detail=f"诗词 #{poem_id} 不存在")
    if not font_filename:
        raise HTTPException(status_code=400, detail="请选择字体")
    if app_state["poem_running"]:
        raise HTTPException(status_code=400, detail="正在生成中，请等待完成")

    text = poem["content"]
    font_path = os.path.join(text_pipeline.ttf_dir, font_filename)
    gen = handwriting.gcode_gen
    params.setdefault("origin_x", gen.origin_x)
    params.setdefault("origin_y", gen.origin_y)

    app_state["poem_running"] = True
    app_state["poem_result"] = None

    def _run():
        try:
            if calligraphy_pipeline and calligraphy_pipeline.is_available:
                def _prog(stage, cur, tot, msg):
                    _broadcast(json.dumps({"type":"calli_progress","data":{"stage":stage,"cur":cur,"total":tot,"msg":msg}}))
                result = calligraphy_pipeline.run_multi_char(text, font_path, params=params, progress_cb=_prog)
            else:
                result = text_pipeline.text_to_gcode_multi(text, font_filename, params=params)

            result.message = f"《{poem['title']}》— {poem['author']} | {result.message}"
            app_state["poem_result"] = result.to_dict()
            _broadcast(json.dumps({"type":"poem_complete","data":app_state["poem_result"]}))
        except Exception as e:
            import traceback; traceback.print_exc()
            app_state["poem_result"] = {"success":False,"message":str(e)}
            _broadcast(json.dumps({"type":"poem_error","data":{"error":str(e)}}))
        finally:
            app_state["poem_running"] = False

    threading.Thread(target=_run, daemon=True).start()
    return {"success": True, "message": "已启动，请等待 WebSocket 推送进度"}


# ═══════════════════════════════════════════════════════════════
#  文字渲染 API (/api/text/*)
# ═══════════════════════════════════════════════════════════════

@app.get("/api/text/status")
async def text_status():
    """查询文字生成状态"""
    return {
        "running": app_state["text_running"],
        "result": app_state["text_result"],
    }


@app.get("/api/text/fonts")
async def text_list_fonts():
    """获取可用字体列表（含预览图）"""
    if text_pipeline is None:
        raise HTTPException(status_code=503, detail="文字流水线不可用：缺少 Pillow 依赖")
    fonts = text_pipeline.get_fonts()
    return {"success": True, "fonts": fonts, "count": len(fonts)}


@app.get("/api/text/font-preview/{filename}")
async def text_font_preview(filename: str, text: str = "永", size: int = 120):
    """获取指定字体渲染预览 PNG"""
    if text_pipeline is None:
        raise HTTPException(status_code=503, detail="文字流水线不可用")
    font_path = os.path.join(text_pipeline.ttf_dir, filename)
    if not os.path.exists(font_path):
        raise HTTPException(status_code=404, detail=f"字体不存在: {filename}")
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("L", (size, size), 255)
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(font_path, size=int(size * 0.7))
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (size - tw) / 2 - bbox[0]
        y = (size - th) / 2 - bbox[1]
        draw.text((x, y), text, font=font, fill=0)
        buf = BytesIO()
        img.save(buf, format="PNG")
        return StreamingResponse(BytesIO(buf.getvalue()), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/text/generate")
async def text_generate(data: dict):
    """输入文字 + 字体 → 异步生成 G-code"""
    if text_pipeline is None:
        raise HTTPException(status_code=503, detail="文字流水线不可用：缺少 Pillow 依赖")

    text = data.get("text", "").strip()
    font_filename = data.get("font", "")
    params = data.get("params", {})

    if not text:
        raise HTTPException(status_code=400, detail="请输入要绘制的文字")
    if not font_filename:
        raise HTTPException(status_code=400, detail="请选择字体")
    if app_state["text_running"]:
        raise HTTPException(status_code=400, detail="正在生成中，请等待完成")

    font_path = os.path.join(text_pipeline.ttf_dir, font_filename)
    gen = handwriting.gcode_gen
    params.setdefault("origin_x", gen.origin_x)
    params.setdefault("origin_y", gen.origin_y)

    app_state["text_running"] = True
    app_state["text_result"] = None

    def _run():
        try:
            if calligraphy_pipeline and calligraphy_pipeline.is_available:
                def _prog(stage, cur, tot, msg):
                    _broadcast(json.dumps({"type":"calli_progress","data":{"stage":stage,"cur":cur,"total":tot,"msg":msg}}))
                result = calligraphy_pipeline.run_multi_char(text, font_path, params=params, progress_cb=_prog)
            else:
                result = text_pipeline.text_to_gcode_multi(text, font_filename, params=params)

            app_state["text_result"] = result.to_dict()
            _broadcast(json.dumps({"type":"text_complete","data":app_state["text_result"]}))
        except Exception as e:
            import traceback; traceback.print_exc()
            app_state["text_result"] = {"success":False,"message":str(e)}
            _broadcast(json.dumps({"type":"text_error","data":{"error":str(e)}}))
        finally:
            app_state["text_running"] = False

    threading.Thread(target=_run, daemon=True).start()
    return {"success": True, "message": "已启动，请等待 WebSocket 推送进度"}


@app.get("/api/text/preview")
async def text_preview(text: str = "", font: str = "", size: int = 256):
    """生成文字预览 PNG"""
    if text_pipeline is None:
        raise HTTPException(status_code=503, detail="文字流水线不可用")
    if not text or not font:
        raise HTTPException(status_code=400, detail="缺少 text 或 font 参数")
    font_path = os.path.join(text_pipeline.ttf_dir, font)
    if not os.path.exists(font_path):
        raise HTTPException(status_code=404, detail=f"字体不存在: {font}")

    b64 = text_pipeline._render_preview(font_path, text, size)
    if b64 is None:
        raise HTTPException(status_code=500, detail=f"渲染预览失败，字体: {font}")
    return {"success": True, "image": b64}


# ═══════════════════════════════════════════════════════════════
#  G-code 工具 API (/api/gcode/*)
# ═══════════════════════════════════════════════════════════════

@app.post("/api/gcode/parse")
async def gcode_parse(data: dict):
    """解析 G-code 为 2D 预览坐标"""
    gcode_text = data.get("gcode", "")
    if not gcode_text:
        raise HTTPException(status_code=400, detail="缺少 gcode")
    parsed = GCodeParser.parse_gcode(gcode_text)
    return {"success": True, **parsed}


@app.get("/api/gcode/settings")
async def gcode_settings_get():
    """获取 G-code 设置"""
    gen = handwriting.gcode_gen
    return {
        "scale": gen.scale,
        "origin_x": gen.origin_x,
        "origin_y": gen.origin_y,
        "safe_z": gen.safe_z,
        "surface_z": gen.surface_z,
        "max_depth": gen.max_depth,
        "feed_rate": gen.feed_rate,
        "travel_feed": gen.travel_feed,
        "work_height": gen.work_height,
    }


@app.post("/api/gcode/settings")
async def gcode_settings_update(data: dict):
    """更新 G-code 设置"""
    gen = handwriting.gcode_gen
    for key in ["scale", "origin_x", "origin_y", "safe_z", "surface_z",
                 "max_depth", "feed_rate", "travel_feed", "work_height"]:
        if key in data:
            setattr(gen, key, data[key])
    return {"success": True, "settings": await gcode_settings_get()}


@app.post("/api/gcode/export")
async def gcode_export(data: dict):
    """导出 G-code 到文件"""
    gcode_text = data.get("gcode", "")
    filename = data.get("filename", f"output_{int(time.time())}.gcode")
    output_dir = config.output_dir
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(gcode_text)

    return {"success": True, "filepath": filepath, "filename": filename}


# ═══════════════════════════════════════════════════════════════
#  日志 API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/logs")
async def get_logs(limit: int = 50):
    """获取最近日志"""
    with _logs_lock:
        logs = list(_recent_logs[-limit:] if limit > 0 else _recent_logs)
        total = len(_recent_logs)
    return {"logs": logs, "total": total}


# ═══════════════════════════════════════════════════════════════
#  WebSocket — 实时通信核心
# ═══════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket 端点：实时推送日志、状态、笔迹数据"""
    await websocket.accept()
    with _ws_lock:
        ws_clients.append(websocket)
    print(f"[WS] 客户端连接，当前连接数: {len(ws_clients)}")

    # 发送初始状态（含最近日志）
    try:
        await websocket.send_text(json.dumps({
            "type": "init",
            "data": {
                "handwriting": handwriting.get_state(),
                "robot_connected": robot.is_connected,
                "robot_port": robot.port_name,
                "streaming": app_state["streaming_enabled"],
                "calibrated": app_state["calibrated"],
                "work_height": app_state["work_height"],
                "gcode_settings": await gcode_settings_get(),
                "calli_running": app_state["calli_running"],
                "calli_progress": app_state["calli_progress"],
                "recent_logs": _recent_logs[-100:],  # 最近100条日志
            },
        }))
    except Exception:
        with _ws_lock:
            if websocket in ws_clients:
                ws_clients.remove(websocket)
        return

    try:
        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)
            msg_type = data.get("type", "")

            if msg_type == "pointer_event":
                # 手写笔事件
                event = data.get("event", {})
                event_type = event.get("type", "move")
                x = event.get("x", 0)
                y = event.get("y", 0)
                pressure = event.get("pressure", 0.5)
                x_tilt = event.get("x_tilt", 0)
                y_tilt = event.get("y_tilt", 0)
                rotation = event.get("rotation", 0)

                if event_type == "down":
                    handwriting.on_pointer_down(x, y, pressure, x_tilt, y_tilt, rotation)
                elif event_type == "move":
                    handwriting.on_pointer_move(x, y, pressure, x_tilt, y_tilt, rotation)
                elif event_type == "up":
                    handwriting.on_pointer_up(x, y, pressure, x_tilt, y_tilt, rotation)
                    # 只在抬笔时同步一次画布状态（前端自己画，不需要 move 时推送）
                    await websocket.send_text(json.dumps({
                        "type": "canvas_update",
                        "data": handwriting.get_state(),
                    }))

            elif msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] 错误: {e}")
    finally:
        with _ws_lock:
            if websocket in ws_clients:
                ws_clients.remove(websocket)
        print(f"[WS] 客户端断开，当前连接数: {len(ws_clients)}")


# ═══════════════════════════════════════════════════════════════
#  启动入口
# ═══════════════════════════════════════════════════════════════

def main():
    """启动服务器"""
    print(f"[robotWriter] 启动统一服务器...")
    print(f"  - 前端目录: {FRONTEND_DIR}")
    print(f"  - 上传目录: {config.upload_dir}")
    print(f"  - 输出目录: {config.output_dir}")
    print(f"  - write 根目录: {config.write_root}")
    print(f"  - faceWrite 根目录: {config.facewrite_root}")
    print(f"  - 书法流水线可用: {calligraphy_pipeline.is_available if calligraphy_pipeline else False}")
    print(f"  - 文字流水线可用: {text_pipeline.is_available if text_pipeline else False}")
    print(f"  - TTF 字体目录: {os.path.join(PACKAGE_DIR, 'ttf')}")
    print(f"  - 诗词库数量: {len(POEMS)} 首")

    uvicorn.run(
        "backend.server:app",
        host=config.host,
        port=config.port,
        reload=config.debug,
        log_level="info",
    )


if __name__ == "__main__":
    main()
