import sys
import os
import tempfile
import subprocess
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QFileDialog,
                             QMessageBox, QStatusBar, QFrame, QSizePolicy)
from PyQt5.QtGui import QPixmap, QImage, QIcon
from PyQt5.QtCore import Qt, QSize

from Pic2Gcode import sketch_to_gcode
from Face_Recognition import crop_largest_face
from SimplePipe import draw_face_sketch_from_image
from CameraGuide import CameraGuideDialog

# ── 默认 G-code 参数 ──
DEFAULT_PARAMS = {
    'machine_width': 100,
    'machine_height': 100,
    'safe_z': 10,
    'work_z': 0,
    'feedrate': 1500,
    'plunge_rate': 1000,
    'min_contour_area': 2,
    'simplify_epsilon': 0.005,
}

# ── 样式表 ──
STYLE = """
QMainWindow {
    background-color: #f5f5f5;
}
QFrame#imageCard {
    background-color: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
}
QLabel#cardTitle {
    font-size: 16px;
    font-weight: bold;
    color: #333333;
    padding: 6px;
}
QLabel#imageLabel {
    background-color: #fafafa;
    border: 1px dashed #d0d0d0;
    border-radius: 4px;
    font-size: 15px;
    color: #999999;
}
QPushButton {
    background-color: #4a90d9;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 10px 20px;
    font-size: 16px;
    font-weight: bold;
    min-width: 140px;
}
QPushButton:hover {
    background-color: #357abd;
}
QPushButton:pressed {
    background-color: #2a5f9e;
}
QPushButton:disabled {
    background-color: #c0c0c0;
    color: #888888;
}
QStatusBar {
    font-size: 14px;
    color: #666666;
    background-color: #eaeaea;
    border-top: 1px solid #d0d0d0;
}
"""


class Pic2GcodeGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pic2Gcode — 人脸照片转 G-code")
        self.setMinimumSize(1250, 720)
        self.setStyleSheet(STYLE)

        # ── 图像数据 ──
        self.current_img_path = None
        self.current_img_cv = None
        self.sketch_img = None
        self.gcode_path = None

        # ── 构建界面 ──
        self._build_ui()

    # ═══════════════════════════════════════════
    #  UI 构建
    # ═══════════════════════════════════════════
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 16, 20, 12)
        root.setSpacing(14)

        # ── 标题 ──
        title = QLabel("Pic2Gcode · 人脸照片转 G-code")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 22px; font-weight: bold; color: #2c3e50; padding: 4px;")
        root.addWidget(title)

        # ── 双图面板 ──
        img_row = QHBoxLayout()
        img_row.setSpacing(16)

        self.left_card = self._make_image_card("原始图片")
        self.right_card = self._make_image_card("素描结果")
        img_row.addWidget(self.left_card, 1)
        img_row.addWidget(self.right_card, 1)
        root.addLayout(img_row, 1)

        # ── 按钮栏 ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        btn_row.addStretch()

        self.load_btn = QPushButton("加载图片")
        self.load_btn.clicked.connect(self.load_image)
        btn_row.addWidget(self.load_btn)

        self.camera_btn = QPushButton("拍摄照片")
        self.camera_btn.clicked.connect(self.open_camera)
        btn_row.addWidget(self.camera_btn)

        self.sketch_btn = QPushButton("提取人脸并生成素描")
        self.sketch_btn.clicked.connect(self.generate_sketch)
        self.sketch_btn.setEnabled(False)
        btn_row.addWidget(self.sketch_btn)

        self.export_btn = QPushButton("导出 G-code")
        self.export_btn.clicked.connect(self.export_gcode)
        self.export_btn.setEnabled(False)
        btn_row.addWidget(self.export_btn)

        self.preview_btn = QPushButton("预览 G-code")
        self.preview_btn.clicked.connect(self.preview_gcode)
        self.preview_btn.setEnabled(False)
        btn_row.addWidget(self.preview_btn)

        btn_row.addStretch()
        root.addLayout(btn_row)

        # ── 状态栏 ──
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就绪 — 请先加载一张人脸照片")

    def _make_image_card(self, title_text):
        """创建带标题的图像卡片"""
        card = QFrame()
        card.setObjectName("imageCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(4)

        header = QLabel(title_text)
        header.setObjectName("cardTitle")
        layout.addWidget(header)

        label = QLabel("等待加载…")
        label.setObjectName("imageLabel")
        label.setAlignment(Qt.AlignCenter)
        label.setMinimumSize(450, 420)
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(label, 1)

        # 将 label 引用保存到 card 上以便后续访问
        card.img_label = label
        return card

    # ═══════════════════════════════════════════
    #  图像显示
    # ═══════════════════════════════════════════
    def _display(self, img, card, is_color=True):
        """在卡片内显示 OpenCV 图像"""
        label = card.img_label
        if img is None or img.size == 0:
            label.setText("（无图像）")
            return

        if len(img.shape) == 2:
            h, w = img.shape
            disp = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif is_color:
            h, w = img.shape[:2]
            disp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            disp = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        if h == 0 or w == 0:
            return

        qimg = QImage(disp.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        if pix.isNull():
            return

        size = label.size()
        if size.width() <= 0 or size.height() <= 0:
            size = QSize(400, 400)

        pix = pix.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pix)

    # ═══════════════════════════════════════════
    #  步骤 1：加载图片
    # ═══════════════════════════════════════════
    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp);;所有文件 (*)")
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片文件")
            return

        self.current_img_path = path
        self.current_img_cv = img
        self.sketch_img = None
        self.gcode_path = None

        self._display(img, self.left_card, is_color=True)
        self.right_card.img_label.setText("等待生成…")
        self.right_card.img_label.setPixmap(QPixmap())

        self.sketch_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)

        self.status.showMessage(f"已加载: {os.path.basename(path)}")

    # ═══════════════════════════════════════════
    #  步骤 1b：摄像头拍摄
    # ═══════════════════════════════════════════
    def open_camera(self):
        """打开引导拍摄对话框，拍照后回传图像到主界面。"""
        img = CameraGuideDialog.get_captured_image(self)
        if img is None:
            return  # 用户取消

        self.current_img_path = None  # 摄像头拍摄，无文件路径
        self.current_img_cv = img
        self.sketch_img = None
        self.gcode_path = None

        self._display(img, self.left_card, is_color=True)
        self.right_card.img_label.setText("等待生成…")
        self.right_card.img_label.setPixmap(QPixmap())

        self.sketch_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)

        self.status.showMessage("已拍摄照片 — 可生成素描")

    # ═══════════════════════════════════════════
    #  步骤 2：提取人脸并生成素描
    # ═══════════════════════════════════════════
    def generate_sketch(self):
        if self.current_img_cv is None:
            QMessageBox.warning(self, "警告", "请先加载图片")
            return

        self.status.showMessage("正在提取人脸…")
        QApplication.processEvents()

        # 1. 裁剪人脸
        try:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                tmp = f.name
            cv2.imwrite(tmp, self.current_img_cv)
            face_roi = crop_largest_face(tmp)
            os.unlink(tmp)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"人脸裁剪失败:\n{e}")
            self.status.showMessage("失败")
            return

        if face_roi is None:
            QMessageBox.warning(self, "提示", "未检测到人脸，请换一张正面照片")
            self.status.showMessage("未检测到人脸")
            return

        # 2. 精细素描
        self.status.showMessage("正在生成素描…")
        QApplication.processEvents()

        try:
            sketch_bgr = draw_face_sketch_from_image(face_roi)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"素描生成失败:\n{e}")
            self.status.showMessage("失败")
            return

        if sketch_bgr is None:
            QMessageBox.warning(self, "提示", "MediaPipe 未检测到人脸特征点")
            self.status.showMessage("未检测到人脸特征点")
            return

        # 3. 转为二值图
        gray = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        self.sketch_img = binary

        self._display(binary, self.right_card, is_color=False)
        self.export_btn.setEnabled(True)
        self.preview_btn.setEnabled(False)
        self.status.showMessage("素描生成完成 — 可导出 G-code")

    # ═══════════════════════════════════════════
    #  步骤 3：导出 G-code
    # ═══════════════════════════════════════════
    def export_gcode(self):
        if self.sketch_img is None:
            QMessageBox.warning(self, "警告", "请先生成素描")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存 G-code", "output.gcode",
            "G-code 文件 (*.gcode *.nc);;所有文件 (*)")
        if not save_path:
            return

        try:
            sketch_to_gcode(
                sketch_img=self.sketch_img,
                output_path=save_path,
                **DEFAULT_PARAMS
            )
            self.gcode_path = save_path
            self.preview_btn.setEnabled(True)
            self.status.showMessage(f"G-code 已保存: {os.path.basename(save_path)}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出失败:\n{e}")
            self.status.showMessage("导出失败")

    # ═══════════════════════════════════════════
    #  步骤 4：预览 G-code
    # ═══════════════════════════════════════════
    def preview_gcode(self):
        if not self.gcode_path or not os.path.exists(self.gcode_path):
            QMessageBox.warning(self, "警告", "没有可预览的 G-code 文件")
            return

        base = os.path.dirname(os.path.abspath(__file__))
        script = os.path.join(base, "Gview", "main.py")
        if not os.path.exists(script):
            QMessageBox.critical(self, "错误", f"预览程序未找到:\n{script}")
            return

        try:
            subprocess.Popen(
                [sys.executable, script, self.gcode_path],
                cwd=os.path.dirname(script),
            )
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法启动预览程序:\n{e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = Pic2GcodeGUI()
    win.show()
    sys.exit(app.exec_())