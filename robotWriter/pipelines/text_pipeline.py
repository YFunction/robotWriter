"""
text_pipeline.py — 文字渲染流水线

功能:
1. 使用 TTF 字体渲染汉字为图像
2. 提取文字轮廓 (OpenCV findContours)
3. 生成 G-code 轨迹
4. 提供字体列表和预览
"""

import os
import sys
import base64
import math
from io import BytesIO
from typing import List, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.config import get_config
from core.data_models import PipelineResult
from core.gcode_utils import GCodeGenerator

# 将 robotWriter 加入 path
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)


class TextPipeline:
    """文字 → 轮廓 → G-code 流水线（依赖 Pillow + OpenCV）"""

    def __init__(self):
        self.config = get_config()
        self.ttf_dir = os.path.join(PACKAGE_DIR, "ttf")

        # 内置渲染尺寸
        self.render_size = 512      # 渲染画布尺寸
        self.font_size = 380        # 字体大小
        self.padding = 20           # 内边距

        # G-code 生成器
        self.gcode_gen = GCodeGenerator()

        # ── 扇形书写区域（半圆环，圆心在原点，上半部分）──
        self.FAN_INNER_R = 220.0   # 内半径 mm
        self.FAN_OUTER_R = 380.0   # 外半径 mm
        self.FAN_MID_R = (self.FAN_INNER_R + self.FAN_OUTER_R) / 2  # 中半径 300mm
        self.CHAR_BASE_SIZE = 256  # 逐字渲染画布 (px)
        self.CHAR_MAX_HEIGHT = self.FAN_OUTER_R - self.FAN_INNER_R  # 最大字高 160mm
        self.CHAR_SPACING_RATIO = 0.15  # 字间距比例

        # 缓存的字体信息
        self._fonts_cache: Optional[List[dict]] = None

    # ═══════════════════════════════════════════════════════
    #  字体管理
    # ═══════════════════════════════════════════════════════

    @property
    def is_available(self) -> bool:
        """检查 ttf 目录和字体文件是否存在"""
        if not os.path.isdir(self.ttf_dir):
            return False
        fonts = self._scan_fonts()
        return len(fonts) > 0

    def _scan_fonts(self) -> List[str]:
        """扫描 ttf 目录下的所有字体文件"""
        if not os.path.isdir(self.ttf_dir):
            return []
        fonts = []
        for f in sorted(os.listdir(self.ttf_dir)):
            if f.lower().endswith(('.ttf', '.otf', '.ttc')):
                fonts.append(f)
        return fonts

    def get_fonts(self) -> List[dict]:
        """获取字体列表，包含预览信息"""
        if self._fonts_cache is not None:
            return self._fonts_cache

        fonts = []
        for filename in self._scan_fonts():
            filepath = os.path.join(self.ttf_dir, filename)
            # 从文件名提取字体名
            name = os.path.splitext(filename)[0]
            try:
                font = ImageFont.truetype(filepath, size=64)
                # 生成预览 SVG（base64 编码的汉字渲染图）
                preview_b64 = self._render_font_preview(filepath)
            except Exception:
                preview_b64 = None

            fonts.append({
                "filename": filename,
                "name": name,
                "path": filepath,
                "preview": preview_b64,
            })

        self._fonts_cache = fonts
        return fonts

    def _render_font_preview(self, font_path: str, text: str = "永") -> Optional[str]:
        """用指定字体渲染一个汉字作为预览，返回 base64 PNG"""
        try:
            img = Image.new("L", (80, 80), 255)
            draw = ImageDraw.Draw(img)
            font = ImageFont.truetype(font_path, size=64)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x = (80 - tw) / 2 - bbox[0]
            y = (80 - th) / 2 - bbox[1]
            draw.text((x, y), text, font=font, fill=0)

            buf = BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"[TextPipeline] 字体预览失败: {e}")
            return None

    def _render_preview(self, font_path: str, text: str, size: int = 256) -> Optional[str]:
        """用指定字体渲染文字为预览图 (base64 PNG)。支持多行文本。"""
        try:
            lines = text.split('\n')
            # 过滤空行
            lines = [l for l in lines if l.strip()]

            if not lines:
                return None

            # 计算最大行字符数
            max_chars = max(len(l) for l in lines)
            total_lines = len(lines)

            # 根据内容和尺寸动态计算字号
            if total_lines == 1 and max_chars == 1:
                font_size = int(size * 0.8)
            elif total_lines == 1:
                font_size = int(size * 1.6 / max(1, max_chars))
            else:
                # 多行：字号 = 画布高度 / 行数 * 0.7
                font_size = int(size * 0.7 / total_lines)

            font_size = max(12, min(font_size, size))  # 限制最小/最大

            font = ImageFont.truetype(font_path, size=font_size)

            # 计算行高
            try:
                sample_bbox = font.getbbox(lines[0] if lines[0] else "永")
                line_height = sample_bbox[3] - sample_bbox[1] + 4
            except Exception:
                line_height = font_size + 4

            total_text_height = line_height * total_lines
            start_y = max(0, (size - total_text_height) // 2)

            img = Image.new("L", (size, size), 255)
            draw = ImageDraw.Draw(img)

            for i, line in enumerate(lines):
                bbox = draw.textbbox((0, 0), line, font=font)
                tw = bbox[2] - bbox[0]
                x = (size - tw) // 2
                y = start_y + i * line_height
                draw.text((x, y), line, font=font, fill=0)

            buf = BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            import traceback
            print(f"[TextPipeline] 预览渲染失败: {e}")
            traceback.print_exc()
            return None

    # ═══════════════════════════════════════════════════════════
    #  逐字渲染（每个汉字 → 256×256 独立画布）
    # ═══════════════════════════════════════════════════════════

    def _render_single_char(self, char: str, font_path: str,
                             size: int = None) -> Tuple[Image.Image, Tuple[int,int,int,int]]:
        """渲染单个汉字到方形画布，返回 (图像, 文字边界框)。

        边界框 = (left, top, right, bottom) 相对于画布坐标。
        """
        size = size or self.CHAR_BASE_SIZE
        img = Image.new("L", (size, size), 255)
        draw = ImageDraw.Draw(img)

        # 初步尝试字号
        font_size = int(size * 0.85)
        font = ImageFont.truetype(font_path, size=font_size)
        bbox = draw.textbbox((0, 0), char, font=font)
        cw = bbox[2] - bbox[0]
        ch = bbox[3] - bbox[1]

        # 如果字太小或太大，调字号使字占画布 75%~90%
        if max(cw, ch) > 0:
            target_ratio = 0.82
            scale = (size * target_ratio) / max(cw, ch)
            new_font_size = int(font_size * scale)
            new_font_size = max(12, min(new_font_size, int(size * 1.2)))
            if abs(new_font_size - font_size) > 5:
                font = ImageFont.truetype(font_path, size=new_font_size)
                bbox = draw.textbbox((0, 0), char, font=font)

        cw = bbox[2] - bbox[0]
        ch = bbox[3] - bbox[1]

        # 居中绘制
        x = (size - cw) / 2 - bbox[0]
        y = (size - ch) / 2 - bbox[1]
        draw.text((x, y), char, font=font, fill=0)

        # 紧贴文字的边界框（用于物理尺寸计算）
        tight_bbox = (x + bbox[0], y + bbox[1], x + bbox[2], y + bbox[3])
        return img, tight_bbox

    # ═══════════════════════════════════════════════════════════
    #  扇形区域布局计算
    # ═══════════════════════════════════════════════════════════

    def _calc_fan_layout(self, chars_bboxes: List[Tuple[int,int,int,int]],
                          params: dict = None) -> List[dict]:
        """在半圆环扇形区域中为每个字计算物理偏移量和缩放。

        扇形：圆心 (0,0)，上半平面 (y>=0)，内半径 220mm，外半径 380mm。
        字水平排列于 y = FAN_MID_R = 300mm 处。

        返回列表，每项: {
            'ox': float,       # X 偏移 (mm)，该字左下角 X
            'oy': float,       # Y 偏移 (mm)，该字左下角 Y
            'cw_mm': float,    # 字物理宽度 (mm)
            'ch_mm': float,    # 字物理高度 (mm)
            'scale': float,    # 像素→mm 缩放比
        }
        """
        if not chars_bboxes:
            return []

        params = params or {}
        N = len(chars_bboxes)

        # ── 1. 计算可用水平空间 ──
        # 字排布的目标 Y = FAN_MID_R（圆心上方 300mm）
        target_y = self.FAN_MID_R
        # 该 Y 处的扇形半宽（只受外半径约束，因为 y > FAN_INNER_R）
        half_width = math.sqrt(max(0, self.FAN_OUTER_R**2 - target_y**2))
        avail_width = half_width * 2  # ≈ 466mm at y=300

        # 留 5% 边距
        usable_width = avail_width * 0.90

        # ── 2. 计算每个字的像素尺寸 → 确定统一物理字高 ──
        px_heights = [max(1, bbox[3] - bbox[1]) for bbox in chars_bboxes]
        px_widths  = [max(1, bbox[2] - bbox[0]) for bbox in chars_bboxes]

        avg_px_h = sum(px_heights) / N
        avg_px_w = sum(px_widths) / N

        # 理想字高：受径向高度限制（最大 160mm，保留 10% 余量）
        max_ch = self.CHAR_MAX_HEIGHT * 0.85
        # 受水平空间限制：N 个字 + (N-1) 个间距
        spacing_mm = self.CHAR_SPACING_RATIO * max_ch  # 预估间距
        char_w_from_width = usable_width / (N + (N-1) * self.CHAR_SPACING_RATIO)
        # 若字宽高比约 1:1，则字高 ≈ 字宽
        ideal_ch = min(max_ch, char_w_from_width)

        # 统一缩放比：像素 → mm
        scale = ideal_ch / avg_px_h

        layout = []
        total_width_mm = 0.0

        for i, bbox in enumerate(chars_bboxes):
            pw = bbox[2] - bbox[0]
            ph = bbox[3] - bbox[1]
            cw_mm = pw * scale
            ch_mm = ph * scale
            # 字左下角 Y：目标中心行减去半个字高
            oy = target_y - ch_mm / 2
            layout.append({
                'ox': 0.0,  # 稍后计算
                'oy': oy,
                'cw_mm': cw_mm,
                'ch_mm': ch_mm,
                'scale': scale,
            })
            total_width_mm += cw_mm

        # ── 3. 计算间距并分配 X 偏移 ──
        if N > 1:
            spacing = (usable_width - total_width_mm) / (N - 1)
            spacing = max(spacing, cw_mm * self.CHAR_SPACING_RATIO)
        else:
            spacing = 0

        start_x = -(total_width_mm + spacing * (N - 1)) / 2
        cum_x = start_x
        for i, info in enumerate(layout):
            info['ox'] = cum_x
            cum_x += info['cw_mm'] + spacing

        return layout

    # ═══════════════════════════════════════════════════════════
    #  多字预览图
    # ═══════════════════════════════════════════════════════════

    def _render_multi_preview(self, char_images: List[Image.Image],
                               layout: List[dict]) -> Optional[str]:
        """将多张逐字渲染图拼成一张预览 PNG (base64)。"""
        if not char_images:
            return None
        try:
            gap = 8  # 预览图间距 px
            total_w = sum(img.width for img in char_images) + gap * (len(char_images) - 1) + 40
            max_h = max(img.height for img in char_images) + 40

            canvas = Image.new("L", (total_w, max_h), 255)
            x = 20
            for img in char_images:
                y = (max_h - img.height) // 2
                canvas.paste(img, (x, y))
                x += img.width + gap

            buf = BytesIO()
            canvas.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"[TextPipeline] 多字预览失败: {e}")
            return None

    # ═══════════════════════════════════════════════════════════
    #  多字 GCode 生成（轮廓模式）
    # ═══════════════════════════════════════════════════════════

    def text_to_gcode_multi(self, text: str, font_filename: str,
                             params: dict = None) -> PipelineResult:
        """多字 GCode 生成。

        - 每个汉字单独渲染 256×256
        - 在半圆环扇形区域内自动排版
        - 提取文字轮廓生成 GCode

        参数:
            text:          要书写的汉字串
            font_filename: ttf 目录下字体文件名
            params:        可选 (machine_width, machine_height, safe_z, work_z, feedrate, origin_x, origin_y)
        """
        import cv2
        from datetime import datetime

        result = PipelineResult(success=False, message="")
        params = params or {}

        safe_z    = params.get("safe_z", self.config.gcode.safe_z)
        work_z    = params.get("work_z", self.config.face.work_z)
        feedrate  = params.get("feedrate", self.config.gcode.feed_rate)
        plunge_rate = params.get("plunge_rate", 1000)

        # ── 1. 字体 ──
        font_path = os.path.join(self.ttf_dir, font_filename)
        if not os.path.exists(font_path):
            result.message = f"字体不存在: {font_filename}"
            return result

        # ── 2. 逐字渲染 ──
        chars = list(text)
        char_images = []
        chars_bboxes = []

        for ch in chars:
            img, bbox = self._render_single_char(ch, font_path)
            char_images.append(img)
            chars_bboxes.append(bbox)

        # ── 3. 扇形布局 ──
        layout = self._calc_fan_layout(chars_bboxes, params)

        # ── 4. 生成预览 ──
        preview_b64 = self._render_multi_preview(char_images, layout)
        if preview_b64:
            result.preview_image = base64.b64decode(preview_b64)

        # ── 5. 逐字生成 GCode ──
        gcode_parts = []
        gcode_parts.append(f"; ========================================")
        gcode_parts.append(f"; robotWriter 多字 G-code (contour)")
        gcode_parts.append(f"; 文字: {text}")
        gcode_parts.append(f"; 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        gcode_parts.append(f"; 扇形区域: R_in={self.FAN_INNER_R} R_out={self.FAN_OUTER_R} mm")
        gcode_parts.append(f"; 字高: {layout[0]['ch_mm']:.1f}mm | 字数: {len(chars)}")
        gcode_parts.append(f"; 安全高度: {safe_z}mm | 工作深度: {work_z}mm")
        gcode_parts.append(f"; ========================================")
        gcode_parts.append(f"G21 ; 毫米单位")
        gcode_parts.append(f"G90 ; 绝对定位")
        gcode_parts.append(f"G17 ; XY 平面")
        gcode_parts.append(f"G0 Z{safe_z:.2f} F{plunge_rate}")

        for i, (ch, info) in enumerate(zip(chars, layout)):
            ox = info['ox']
            oy = info['oy']
            scale = info['scale']

            seg_gcode = self._char_contour_gcode(
                char_images[i], ox, oy, scale,
                safe_z, work_z, feedrate, plunge_rate
            )

            if seg_gcode:
                gcode_parts.append(f"; --- 字[{i+1}]: 「{ch}」 offset=({ox:.1f},{oy:.1f}) ---")
                gcode_parts.append(seg_gcode)

        # 尾部
        gcode_parts.append(f"G0 Z{safe_z:.2f} F{plunge_rate}")
        gcode_parts.append(f"G0 X0 Y0 F{plunge_rate}")

        result.success = True
        result.gcode = '\n'.join(gcode_parts)
        result.message = f"「{text}」{len(chars)} 字 G-code 生成成功，字高 {layout[0]['ch_mm']:.1f}mm"
        return result

    def _char_contour_gcode(self, char_img: Image.Image,
                             ox: float, oy: float, scale: float,
                             safe_z: float, work_z: float,
                             feedrate: int, plunge_rate: int) -> str:
        """单个字的轮廓 GCode 段（带偏移, ox/oy 为字左下角物理坐标 mm）。
        scale = mm_per_pixel
        """
        import cv2
        size = char_img.width  # 256

        arr = np.array(char_img)
        _, binary = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = getattr(self.config.face, 'min_contour_area', 2)
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        contours.sort(key=cv2.contourArea, reverse=True)

        if not contours:
            return ""

        lines = []
        epsilon = getattr(self.config.face, 'simplify_epsilon', 0.002)

        for contour in contours:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon * peri, True)
            pts = approx.reshape(-1, 2)

            if len(pts) < 2:
                continue

            for pi, pt in enumerate(pts):
                px, py = float(pt[0]), float(pt[1])
                # 像素 → 物理坐标（左下角原点，Y 翻转）
                mx = ox + px * scale
                my = oy + (size - py) * scale

                if pi == 0:
                    lines.append(f"G0 X{mx:.3f} Y{my:.3f} F{plunge_rate}")
                    lines.append(f"G1 Z{work_z:.3f} F{plunge_rate}")
                else:
                    lines.append(f"G1 X{mx:.3f} Y{my:.3f} Z{work_z:.3f} F{feedrate}")

            lines.append(f"G0 Z{safe_z:.2f} F{plunge_rate}")

        return '\n'.join(lines)

    def text_to_gcode(self, text: str, font_filename: str,
                       params: dict = None) -> PipelineResult:
        """
        输入汉字 + 字体 → 生成 G-code

        参数:
            text:          要渲染的汉字
            font_filename: ttf 目录下的字体文件名
            params:        可选参数 (machine_width, machine_height, safe_z, work_z, feedrate)

        返回:
            PipelineResult (success, gcode, preview_image, message)
        """
        result = PipelineResult(success=False, message="")

        # 1. 参数
        params = params or {}
        machine_w = params.get("machine_width", self.config.face.machine_width)
        machine_h = params.get("machine_height", self.config.face.machine_height)
        safe_z = params.get("safe_z", self.config.gcode.safe_z)
        work_z = params.get("work_z", self.config.face.work_z)
        feedrate = params.get("feedrate", self.config.gcode.feed_rate)
        plunge_rate = params.get("plunge_rate", 1000)

        # 2. 查找字体
        font_path = os.path.join(self.ttf_dir, font_filename)
        if not os.path.exists(font_path):
            result.message = f"字体文件不存在: {font_filename}"
            return result

        # 3. 渲染文字为图像
        try:
            img = Image.new("L", (self.render_size, self.render_size), 255)
            draw = ImageDraw.Draw(img)

            font = ImageFont.truetype(font_path, size=self.font_size)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x = (self.render_size - tw) / 2 - bbox[0]
            y = (self.render_size - th) / 2 - bbox[1]
            draw.text((x, y), text, font=font, fill=0)

            # 保存预览图
            buf = BytesIO()
            img.save(buf, format="PNG")
            result.preview_image = buf.getvalue()

        except Exception as e:
            result.message = f"文字渲染失败: {e}"
            return result

        # 4. 提取轮廓
        contours = self._extract_contours(np.array(img))
        if not contours:
            result.message = "未提取到文字轮廓，请检查输入的文字"
            return result

        # 5. 生成 G-code
        origin_x = params.get("origin_x", 0)
        origin_y = params.get("origin_y", 0)
        gcode = self._contours_to_gcode(contours, machine_w, machine_h,
                                         safe_z, work_z, feedrate, plunge_rate,
                                         origin_x, origin_y)

        result.success = True
        result.gcode = gcode
        result.message = f"文字「{text}」G-code 生成成功，共 {len(contours)} 条轮廓"

        return result

    def _extract_contours(self, img_array: np.ndarray) -> List[np.ndarray]:
        """
        从渲染文字图像中提取轮廓

        参数:
            img_array:  灰度图 (0=文字, 255=背景)

        返回:
            轮廓点列表（每个轮廓是 N×1×2 的 numpy 数组）
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("轮廓提取需要 opencv-python")

        # 二值化
        _, binary = cv2.threshold(img_array, 127, 255, cv2.THRESH_BINARY_INV)

        # 查找外轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        # 过滤太小的轮廓
        min_area = getattr(self.config.face, 'min_contour_area', 2)
        filtered = [c for c in contours if cv2.contourArea(c) >= min_area]

        # 按面积从大到小排序
        filtered.sort(key=cv2.contourArea, reverse=True)

        return filtered

    def _contours_to_gcode(self, contours: List[np.ndarray],
                            machine_w: float, machine_h: float,
                            safe_z: float, work_z: float,
                            feedrate: int, plunge_rate: int,
                            origin_x: float = 0.0, origin_y: float = 0.0) -> str:
        """
        将轮廓列表转换为 G-code

        坐标映射: 图像像素 → 机器坐标 (mm)
        图像坐标 (x,y) → 机器坐标 (mx, my):
            mx = (x / render_size) * machine_w + origin_x
            my = ((render_size - y) / render_size) * machine_h + origin_y  (Y 轴翻转)
        """
        import cv2

        lines = []
        size = self.render_size

        # 头部
        from datetime import datetime
        lines.append(f"; ========================================")
        lines.append(f"; robotWriter 文字 G-code")
        lines.append(f"; 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"; 工作区域: {machine_w}×{machine_h} mm")
        lines.append(f"; 原点偏移: X={origin_x} Y={origin_y} mm")
        lines.append(f"; 安全高度: {safe_z} mm")
        lines.append(f"; 工作深度: {work_z} mm")
        lines.append(f"; 轮廓数量: {len(contours)}")
        lines.append(f"; ========================================")
        lines.append(f"G21 ; 毫米单位")
        lines.append(f"G90 ; 绝对定位")
        lines.append(f"G17 ; XY 平面")
        lines.append(f"G0 Z{safe_z:.2f} F{plunge_rate}")

        for ci, contour in enumerate(contours):
            # 简化轮廓（减少点数）
            epsilon = getattr(self.config.face, 'simplify_epsilon', 0.002) * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            points = approx.reshape(-1, 2)

            if len(points) < 2:
                continue

            # 映射到机器坐标
            for pi, pt in enumerate(points):
                px, py = float(pt[0]), float(pt[1])
                mx = (px / size) * machine_w + origin_x
                my = ((size - py) / size) * machine_h + origin_y  # Y 翻转

                if pi == 0:
                    # 移动到起点 → 下刀
                    lines.append(f"G0 X{mx:.3f} Y{my:.3f} F{plunge_rate}")
                    lines.append(f"G1 Z{work_z:.3f} F{plunge_rate}")
                else:
                    lines.append(f"G1 X{mx:.3f} Y{my:.3f} Z{work_z:.3f} F{feedrate}")

            # 抬刀
            lines.append(f"G0 Z{safe_z:.2f} F{plunge_rate}")

        # 尾部（不关电机，保持上电状态）
        lines.append(f"G0 Z{safe_z:.2f} F{plunge_rate}")
        lines.append(f"G0 X0 Y0 F{plunge_rate}")

        return '\n'.join(lines)
