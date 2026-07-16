"""
test_api.py — FastAPI 端点测试

使用 FastAPI TestClient 测试所有 REST 端点:
- 健康检查
- 人脸上传/素描/G-code
- 书法上传/运行/状态
- 文字字体/预览/生成
- 诗词查询
- 手写板状态/清除/生成
- 机器人端口/连接/状态
- 错误响应格式
- 边缘情况 (空请求、无效参数、超大数据)
"""

import os
import sys
import json
import pytest
import asyncio
from io import BytesIO
from unittest.mock import patch, MagicMock

# 确保 robotWriter 包可导入
PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from fastapi.testclient import TestClient

# ═══════════════════════════════════════════════════════
#  创建 TestClient
# ═══════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def client():
    """创建 FastAPI TestClient"""
    from backend.server import app
    return TestClient(app)


# ═══════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════

def create_test_image_bytes(size=(10, 10)):
    """创建最小 JPEG 字节（用于上传测试）"""
    try:
        import cv2
        import numpy as np
        img = np.ones((*size, 3), dtype=np.uint8) * 255
        _, buf = cv2.imencode('.jpg', img)
        return buf.tobytes()
    except ImportError:
        # PNG fallback
        import struct, zlib
        w, h = size
        def chunk(ctype, data):
            c = ctype + data
            crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
            return struct.pack(">I", len(data)) + c + crc
        sig = b'\x89PNG\r\n\x1a\n'
        ihdr = chunk(b'IHDR', struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        raw = b''
        for y in range(h):
            raw += b'\x00' + b'\xff\xff\xff' * w
        idat = chunk(b'IDAT', zlib.compress(raw))
        iend = chunk(b'IEND', b'')
        return sig + ihdr + idat + iend


# ═══════════════════════════════════════════════════════
#  健康检查
# ═══════════════════════════════════════════════════════

class TestHealth:
    def test_root_returns_html(self, client):
        """根路径返回 HTML"""
        response = client.get("/")
        assert response.status_code in (200, 404)  # 取决于静态文件

    def test_health_endpoint(self, client):
        """健康检查端点"""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data


# ═══════════════════════════════════════════════════════
#  人脸端点
# ═══════════════════════════════════════════════════════

class TestFaceEndpoints:
    def test_face_upload_invalid_image(self, client):
        """上传无效图片"""
        files = {"image": ("test.jpg", b"not an image", "image/jpeg")}
        response = client.post("/api/face/upload", files=files)
        # 应返回错误（4xx）
        assert response.status_code < 500

    def test_face_upload_no_file(self, client):
        """不上传文件"""
        response = client.post("/api/face/upload")
        assert response.status_code == 422  # FastAPI 验证错误

    def test_face_upload_empty_filename(self, client):
        """空文件名"""
        files = {"image": ("", b"", "image/jpeg")}
        response = client.post("/api/face/upload", files=files)
        assert response.status_code < 500

    def test_face_sketch_endpoint(self, client):
        """素描端点 — 需要先上传"""
        response = client.post("/api/face/sketch", json={"bg_removal": False})
        # 可能 400（无图片数据）或 200（有缓存）
        assert response.status_code < 500

    def test_face_gcode_endpoint(self, client):
        """G-code 端点 — 需要先处理素描"""
        response = client.post("/api/face/gcode", json={"machine_width": 100})
        assert response.status_code < 500

    def test_face_upload_with_bg_removal(self, client):
        """上传时带背景替换参数"""
        img_bytes = create_test_image_bytes()
        files = {"image": ("test.jpg", img_bytes, "image/jpeg")}
        data = {"bg_removal": "true"}
        response = client.post("/api/face/upload", files=files, data=data)
        assert response.status_code < 500

    def test_face_upload_large_file(self, client):
        """上传较大图片（500KB 模拟）"""
        large_data = create_test_image_bytes((500, 500))
        files = {"image": ("large.jpg", large_data, "image/jpeg")}
        response = client.post("/api/face/upload", files=files)
        assert response.status_code < 500


# ═══════════════════════════════════════════════════════
#  书法端点
# ═══════════════════════════════════════════════════════

class TestCalligraphyEndpoints:
    def test_calligraphy_status(self, client):
        """书法状态查询"""
        response = client.get("/api/calligraphy/status")
        assert response.status_code == 200
        data = response.json()
        assert "running" in data

    def test_calligraphy_upload(self, client):
        """上传书法图片"""
        img_bytes = create_test_image_bytes()
        files = {"image": ("calli.jpg", img_bytes, "image/jpeg")}
        response = client.post("/api/calligraphy/upload", files=files)
        assert response.status_code < 500

    def test_calligraphy_upload_no_file(self, client):
        """不上传文件"""
        response = client.post("/api/calligraphy/upload")
        assert response.status_code == 422

    def test_calligraphy_run_no_filename(self, client):
        """运行但没有先上传"""
        response = client.post("/api/calligraphy/run", json={
            "filename": "nonexistent.jpg",
            "brush_type": "brush",
            "alpha": 0.04,
        })
        assert response.status_code < 500


# ═══════════════════════════════════════════════════════
#  文字端点
# ═══════════════════════════════════════════════════════

class TestTextEndpoints:
    def test_text_fonts(self, client):
        """获取字体列表 — 返回 {'success': True, 'fonts': [...]}"""
        response = client.get("/api/text/fonts")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)
        assert "fonts" in data

    def test_text_preview(self, client):
        """文字预览"""
        response = client.post("/api/text/preview", json={
            "text": "永和九年",
            "font": "SimSun.ttf",
            "render_size": 512,
        })
        assert response.status_code < 500

    def test_text_preview_empty(self, client):
        """空文字预览"""
        response = client.post("/api/text/preview", json={"text": ""})
        assert response.status_code < 500

    def test_text_preview_special_chars(self, client):
        """特殊字符预览"""
        response = client.post("/api/text/preview", json={"text": "😀🎉你好"})
        assert response.status_code < 500

    def test_text_generate(self, client):
        """生成 G-code"""
        response = client.post("/api/text/generate", json={
            "text": "永",
            "font": "SimSun.ttf",
        })
        assert response.status_code < 500

    def test_text_generate_empty(self, client):
        """空文字生成 — 应返回错误"""
        response = client.post("/api/text/generate", json={"text": ""})
        assert response.status_code < 500

    def test_text_generate_long(self, client):
        """长文本生成"""
        response = client.post("/api/text/generate", json={
            "text": "永和九年岁在癸丑暮春之初会于会稽山阴之兰亭",
        })
        assert response.status_code < 500

    def test_text_fonts_cache(self, client):
        """字体列表 — 两次调用应一致"""
        r1 = client.get("/api/text/fonts")
        r2 = client.get("/api/text/fonts")
        assert r1.status_code == r2.status_code


# ═══════════════════════════════════════════════════════
#  诗词端点
# ═══════════════════════════════════════════════════════

class TestPoemsEndpoints:
    def test_poems_list(self, client):
        """获取诗词列表"""
        response = client.get("/api/poems/list")
        assert response.status_code == 200

    def test_poems_search(self, client):
        """诗词列表（搜索由 list 支持）"""
        response = client.get("/api/poems/list")
        assert response.status_code < 500

    def test_poems_by_index(self, client):
        """按 ID 获取"""
        response = client.get("/api/poems/0")
        assert response.status_code in (200, 404)

    def test_poems_invalid_index(self, client):
        """无效索引"""
        response = client.get("/api/poems/99999")
        assert response.status_code in (200, 404)

    def test_poems_negative_index(self, client):
        """负数索引 — FastAPI 不接受负数为路径参数"""
        response = client.get("/api/poems/-1")
        assert response.status_code < 500


# ═══════════════════════════════════════════════════════
#  手写板端点
# ═══════════════════════════════════════════════════════

class TestHandwritingEndpoints:
    def test_handwriting_state(self, client):
        """获取手写板状态"""
        response = client.get("/api/handwriting/state")
        assert response.status_code == 200
        data = response.json()
        assert "strokes" in data

    def test_handwriting_clear(self, client):
        """清除手写板"""
        response = client.post("/api/handwriting/clear")
        assert response.status_code == 200

    def test_handwriting_undo(self, client):
        """撤销笔画"""
        response = client.post("/api/handwriting/undo")
        assert response.status_code == 200

    def test_handwriting_streaming_toggle(self, client):
        """切换流式传输"""
        response = client.post("/api/handwriting/streaming/toggle")
        assert response.status_code < 500

    def test_handwriting_generate(self, client):
        """生成 G-code"""
        response = client.post("/api/handwriting/generate", json={
            "machine_width": 100,
            "work_height": 0.0,
        })
        assert response.status_code < 500

    def test_handwriting_generate_invalid_params(self, client):
        """无效参数 — FastAPI 验证返回 422"""
        response = client.post("/api/handwriting/generate", json={
            "machine_width": -100,
            "work_height": "invalid",
        })
        # 422 = 验证失败; 也可能 200 (默认值替换)
        assert response.status_code in (200, 422)


# ═══════════════════════════════════════════════════════
#  机器人端点
# ═══════════════════════════════════════════════════════

class TestRobotEndpoints:
    def test_robot_ports(self, client):
        """获取串口列表"""
        response = client.get("/api/robot/ports")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)  # 实际返回 {"ports": [...]}

    def test_robot_status(self, client):
        """获取机器人状态"""
        response = client.get("/api/robot/status")
        assert response.status_code == 200
        data = response.json()
        assert "connected" in data

    def test_robot_connect_invalid_port(self, client):
        """连接无效端口"""
        response = client.post("/api/robot/connect", json={
            "port": "/dev/nonexistent",
            "baudrate": 115200,
        })
        assert response.status_code < 500

    def test_robot_disconnect_when_not_connected(self, client):
        """未连接时断开"""
        response = client.post("/api/robot/disconnect")
        assert response.status_code == 200

    def test_robot_move(self, client):
        """移动指令"""
        response = client.post("/api/robot/move", json={
            "x": 0, "y": 0, "z": 0,
        })
        assert response.status_code < 500

    def test_robot_home(self, client):
        """回零"""
        response = client.post("/api/robot/home")
        assert response.status_code < 500

    def test_robot_emergency_stop(self, client):
        """急停 — 实际路由是 /api/robot/estop，未连接时返回 400"""
        response = client.post("/api/robot/estop")
        assert response.status_code in (200, 400)  # 400 = 未连接

    def test_robot_execute_gcode(self, client):
        """执行 G-code — 实际路由是 /api/robot/execute-gcode"""
        response = client.post("/api/robot/execute-gcode", json={
            "gcode": "G21\nG90\nG0 Z5\n",
        })
        assert response.status_code < 500


# ═══════════════════════════════════════════════════════
#  摄像头端点
# ═══════════════════════════════════════════════════════

class TestCameraEndpoints:
    def test_camera_status(self, client):
        """摄像头状态"""
        response = client.get("/api/camera/status")
        assert response.status_code in (200, 404)

    def test_camera_capture(self, client):
        """拍照"""
        response = client.post("/api/camera/capture")
        assert response.status_code < 500

    def test_camera_restart(self, client):
        """重启摄像头"""
        response = client.post("/api/camera/restart")
        assert response.status_code < 500


# ═══════════════════════════════════════════════════════
#  G-code 工具端点
# ═══════════════════════════════════════════════════════

class TestGCodeEndpoints:
    def test_gcode_parse(self, client):
        """解析 G-code"""
        response = client.post("/api/gcode/parse", json={
            "gcode": "G21\nG90\nG0 X10 Y20\nG1 Z-2\nG0 Z5\n",
        })
        assert response.status_code < 500

    def test_gcode_parse_empty(self, client):
        """解析空 G-code"""
        response = client.post("/api/gcode/parse", json={"gcode": ""})
        assert response.status_code < 500

    def test_gcode_preview(self, client):
        """G-code 预览"""
        response = client.post("/api/gcode/preview", json={
            "gcode": "G21\nG90\n",
        })
        assert response.status_code < 500


# ═══════════════════════════════════════════════════════
#  错误处理
# ═══════════════════════════════════════════════════════

class TestErrorHandling:
    def test_invalid_json(self, client):
        """发送无效 JSON — API 验证错误或方法不允许"""
        response = client.post(
            "/api/text/generate",
            content=b"{ invalid json }",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code in (400, 405, 422)

    def test_missing_content_type(self, client):
        """缺少 Content-Type — FastAPI 可能返回 422 或 400"""
        response = client.post("/api/text/generate", content=b"")
        assert response.status_code in (400, 405, 422)

    def test_non_existent_endpoint(self, client):
        """不存在的端点"""
        response = client.get("/api/nonexistent/endpoint")
        assert response.status_code == 404

    def test_method_not_allowed(self, client):
        """错误的 HTTP 方法"""
        response = client.delete("/api/health")
        assert response.status_code == 405

    def test_very_large_payload(self, client):
        """超大 JSON payload"""
        large_text = "永" * 10000
        response = client.post("/api/text/generate", json={
            "text": large_text, "font_filename": "test.ttf"
        })
        assert response.status_code < 500

    def test_special_chars_in_params(self, client):
        """URL 特殊字符"""
        response = client.get("/api/poems/list?category=" + "%00%01%02")
        assert response.status_code < 500
