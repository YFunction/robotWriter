# CameraGuide.py
import cv2
import numpy as np
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QMessageBox)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer


# ═══════════════════════════════════════════════════════════════
#  虚线绘制工具
# ═══════════════════════════════════════════════════════════════

def draw_dashed_on_points(img, pts, color, thickness, dash_len=10, gap_len=8):
    """沿点序列行走，交替绘制实线段与空白段，形成虚线效果。"""
    if len(pts) < 2:
        return

    phase = 'dash'
    phase_remaining = dash_len

    for i in range(len(pts) - 1):
        p1 = pts[i].astype(np.float64)
        p2 = pts[i + 1].astype(np.float64)
        seg_vec = p2 - p1
        seg_len = np.linalg.norm(seg_vec)
        if seg_len < 0.001:
            continue

        seg_dir = seg_vec / seg_len
        seg_pos = 0.0

        while seg_pos < seg_len:
            remaining = seg_len - seg_pos
            step = min(phase_remaining, remaining)

            if phase == 'dash':
                start_pt = (p1 + seg_dir * seg_pos).astype(np.int32)
                end_pt = (p1 + seg_dir * (seg_pos + step)).astype(np.int32)
                cv2.line(img, tuple(start_pt), tuple(end_pt), color, thickness)

            seg_pos += step
            phase_remaining -= step

            if phase_remaining < 0.001:
                phase = 'gap' if phase == 'dash' else 'dash'
                phase_remaining = gap_len if phase == 'gap' else dash_len


def draw_dashed_ellipse(img, center, axes, color, thickness,
                        dash_len=10, gap_len=8, n_pts=300):
    """在图像上绘制虚线椭圆。"""
    cx, cy = center
    a, b = axes
    pts = []
    for t in np.linspace(0, 2 * np.pi, n_pts):
        x = int(cx + a * np.cos(t))
        y = int(cy + b * np.sin(t))
        pts.append([x, y])
    pts = np.array(pts, dtype=np.int32)
    draw_dashed_on_points(img, pts, color, thickness, dash_len, gap_len)
    # 闭合首尾
    draw_dashed_on_points(img, np.array([pts[-1], pts[0]], dtype=np.int32),
                          color, thickness, dash_len, gap_len)


def draw_dashed_polygon(img, pts, color, thickness, dash_len=10, gap_len=8):
    """在图像上绘制虚线多边形（闭合）。"""
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        seg = np.array([p1, p2], dtype=np.int32)
        draw_dashed_on_points(img, seg, color, thickness, dash_len, gap_len)


# ═══════════════════════════════════════════════════════════════
#  引导拍摄对话框
# ═══════════════════════════════════════════════════════════════

DIALOG_STYLE = """
QDialog {
    background-color: #f0f0f0;
}
QLabel#videoLabel {
    background-color: #000000;
    border: 2px solid #cccccc;
    border-radius: 6px;
}
QPushButton#captureBtn {
    background-color: #27ae60;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 10px 28px;
    font-size: 16px;
    font-weight: bold;
    min-width: 130px;
}
QPushButton#captureBtn:hover {
    background-color: #219a52;
}
QPushButton#captureBtn:disabled {
    background-color: #b0b0b0;
    color: #888888;
}
QPushButton#cancelBtn {
    background-color: #e0e0e0;
    color: #333333;
    border: none;
    border-radius: 6px;
    padding: 10px 28px;
    font-size: 16px;
    min-width: 100px;
}
QPushButton#cancelBtn:hover {
    background-color: #cccccc;
}
"""


class CameraGuideDialog(QDialog):
    """摄像头引导拍摄对话框。

    打开默认摄像头，在实时画面上叠加虚线引导框
    （人脸椭圆 + 肩膀梯形），引导用户对准后拍照。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("拍照引导")
        self.setMinimumSize(800, 680)
        self.setModal(True)
        self.setStyleSheet(DIALOG_STYLE)

        # ── 状态 ──
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self.captured_image = None       # 拍照结果（BGR）
        self.current_raw_frame = None    # 当前原始帧（无叠加）

        # ── 构建 UI ──
        self._build_ui()

        # ── 打开摄像头 ──
        self._open_camera()

    # ═══════════════════════════════════════════
    #  UI 构建
    # ═══════════════════════════════════════════

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # 提示文字
        hint = QLabel("请将面部对准虚线引导框，调整好后点击「拍照」")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet(
            "font-size: 15px; color: #444444; padding: 6px;"
            "background: #ffffff; border-radius: 4px;"
        )
        root.addWidget(hint)

        # 视频画面
        self.video_label = QLabel("正在打开摄像头…")
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 460)
        root.addWidget(self.video_label, 1)

        # 按钮栏
        btn_row = QHBoxLayout()
        btn_row.setSpacing(14)
        btn_row.addStretch()

        self.capture_btn = QPushButton("📷 拍照")
        self.capture_btn.setObjectName("captureBtn")
        self.capture_btn.setEnabled(False)
        self.capture_btn.clicked.connect(self._capture)
        btn_row.addWidget(self.capture_btn)

        cancel_btn = QPushButton("取消")
        cancel_btn.setObjectName("cancelBtn")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        btn_row.addStretch()
        root.addLayout(btn_row)

    # ═══════════════════════════════════════════
    #  摄像头
    # ═══════════════════════════════════════════

    def _open_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            QMessageBox.warning(self, "摄像头错误",
                                "无法打开摄像头，请检查设备是否连接。")
            self.reject()
            return

        self.capture_btn.setEnabled(True)
        self.timer.start(30)  # ≈33 fps

    # ═══════════════════════════════════════════
    #  帧刷新
    # ═══════════════════════════════════════════

    def _update_frame(self):
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return

        # 水平镜像 — 模拟镜子
        frame = cv2.flip(frame, 1)
        self.current_raw_frame = frame.copy()

        # 叠加引导线
        display = self._draw_guide_overlay(frame)

        # BGR → RGB → QPixmap
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        if pix.isNull():
            return

        # 缩放至标签大小
        pix = pix.scaled(self.video_label.size(),
                         Qt.KeepAspectRatio,
                         Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    # ═══════════════════════════════════════════
    #  引导叠加层
    # ═══════════════════════════════════════════

    def _draw_guide_overlay(self, frame):
        """在帧上叠加半透明虚线引导框。"""
        h, w = frame.shape[:2]

        # 创建叠加图层
        overlay = np.zeros_like(frame)

        # ── 人脸椭圆引导 ──
        face_cx = w // 2
        face_cy = int(h * 0.36)
        face_a = int(w * 0.19)   # 半宽
        face_b = int(h * 0.24)   # 半高

        guide_color = (255, 255, 255)  # 白色
        dash_len = 10
        gap_len = 8
        thickness = 2

        draw_dashed_ellipse(overlay,
                            center=(face_cx, face_cy),
                            axes=(face_a, face_b),
                            color=guide_color,
                            thickness=thickness,
                            dash_len=dash_len,
                            gap_len=gap_len)

        # 椭圆中心十字参考点（小圆点）
        cv2.circle(overlay, (face_cx, face_cy), 4, guide_color, -1)

        # ── 肩膀梯形引导 ──
        shoulder_top_y = face_cy + face_b + int(h * 0.02)
        shoulder_bottom_y = face_cy + face_b + int(h * 0.30)
        shoulder_top_half = int(face_a * 0.75)
        shoulder_bottom_half = int(w * 0.32)

        trapezoid = np.array([
            [face_cx - shoulder_top_half,    shoulder_top_y],
            [face_cx - shoulder_bottom_half, shoulder_bottom_y],
            [face_cx + shoulder_bottom_half, shoulder_bottom_y],
            [face_cx + shoulder_top_half,    shoulder_top_y],
        ], dtype=np.int32)

        draw_dashed_polygon(overlay, trapezoid, guide_color, thickness,
                            dash_len=dash_len, gap_len=gap_len)

        # ── 提示文字 ──
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = "Face Here"
        text_size = cv2.getTextSize(text, font, 0.6, 1)[0]
        text_x = face_cx - text_size[0] // 2
        text_y = face_cy - face_b - 12
        cv2.putText(overlay, text, (text_x, text_y),
                    font, 0.6, guide_color, 1, cv2.LINE_AA)

        # 肩膀提示
        text2 = "Shoulders"
        ts2 = cv2.getTextSize(text2, font, 0.5, 1)[0]
        cv2.putText(overlay, text2,
                    (face_cx - ts2[0] // 2,
                     shoulder_top_y + int(h * 0.04)),
                    font, 0.5, guide_color, 1, cv2.LINE_AA)

        # ── 混合 ──
        result = cv2.addWeighted(frame, 0.72, overlay, 0.28, 0)
        return result

    # ═══════════════════════════════════════════
    #  拍照
    # ═══════════════════════════════════════════

    def _capture(self):
        """保存当前原始帧并关闭对话框。"""
        if self.current_raw_frame is not None:
            self.captured_image = self.current_raw_frame.copy()

        self._release_camera()
        self.accept()

    # ═══════════════════════════════════════════
    #  资源释放
    # ═══════════════════════════════════════════

    def _release_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def closeEvent(self, event):
        self._release_camera()
        super().closeEvent(event)

    def reject(self):
        self._release_camera()
        super().reject()

    # ═══════════════════════════════════════════
    #  静态便捷入口
    # ═══════════════════════════════════════════

    @staticmethod
    def get_captured_image(parent=None):
        """打开引导对话框并返回拍摄的照片（BGR）。

        Returns:
            np.ndarray | None: 拍摄的 BGR 图像，用户取消则返回 None。
        """
        dialog = CameraGuideDialog(parent)
        if dialog.exec_() == QDialog.Accepted:
            return dialog.captured_image
        return None
