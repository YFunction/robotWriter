"""
face_pipeline.py — 人脸照片转素描 G-code 流水线

封装 faceWrite 项目的完整处理流程：
1. 人脸检测与裁剪 (Face_Recognition)
2. 精细素描生成 (SimplePipe + MediaPipe + SegFace)
3. 素描转 G-code (Pic2Gcode)
"""

import os
import sys
import tempfile
from typing import Optional, Dict, Any

from core.config import FacePipelineConfig, get_config
from core.data_models import PipelineResult

# 将 faceWrite 目录加入 path
FACEWRITE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "faceWrite"
)
FACEWRITE_DIR = os.path.abspath(FACEWRITE_DIR)


class FacePipeline:
    """人脸 → 素描 → G-code 流水线（依赖 cv2, numpy, mediapipe, torch）"""

    def __init__(self, config: FacePipelineConfig = None):
        self.config = config or get_config().face
        self._available = None  # 延迟检测

    @property
    def is_available(self) -> bool:
        """检查基础依赖是否可用（cv2 + numpy），纯 OpenCV 后备方案"""
        if self._available is None:
            try:
                import cv2
                import numpy as np
                self._available = True
            except ImportError:
                self._available = False
        return self._available

    @property
    def is_available_full(self) -> bool:
        """检查完整 AI 依赖（torch + mediapipe + facewrite SimplePipe）"""
        try:
            import torch
            import mediapipe
            self._ensure_facewrite_path()
            from SimplePipe import draw_face_sketch_from_image
            return True
        except ImportError:
            return False

    @property
    def has_facewrite_basic(self) -> bool:
        """检查新版 faceWrite 基础模块（Face_Recognition + Pic2Gcode）"""
        try:
            self._ensure_facewrite_path()
            from Face_Recognition import crop_largest_face
            from Pic2Gcode import sketch_to_gcode
            return True
        except ImportError:
            return False

    @staticmethod
    def _ensure_facewrite_path():
        """确保 faceWrite 目录在 sys.path 中"""
        if FACEWRITE_DIR not in sys.path:
            sys.path.insert(0, FACEWRITE_DIR)

    # ═══════════════════════════════════════════════════════════
    #  背景替换算法
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def remove_background(face_img):
        """
        将人脸图像的背景替换为纯白色。

        算法：肤色识别（HSV + YCrCb 双空间）→ 人像蒙版 → 替换背景
        不依赖任何外部模型，只用 OpenCV 内置的色彩分析方法。

        Args:
            face_img: BGR 格式的人脸裁剪图像 (numpy array)

        Returns:
            背景替换为纯白的 BGR 图像
        """
        import cv2
        import numpy as np

        h, w = face_img.shape[:2]

        # ═══════════════════ 策略 1: MediaPipe Selfie Segmentation ═══════════════════
        try:
            import mediapipe as mp
            seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
            rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            results = seg.process(rgb)
            seg.close()
            if results.segmentation_mask is not None:
                mask = (results.segmentation_mask * 255).astype(np.uint8)
                mask = cv2.GaussianBlur(mask, (5, 5), 0)
                mask_3ch = mask.astype(np.float32)[:, :, np.newaxis] / 255.0
                white_bg = np.full_like(face_img, 255, dtype=np.float32)
                fg = face_img.astype(np.float32)
                return (fg * mask_3ch + white_bg * (1.0 - mask_3ch)).astype(np.uint8)
        except Exception:
            pass

        # ═══════════════════ 策略 2: 肤色识别（HSV + YCrCb） ═══════════════════
        # 这是真正的"识别"方法——基于人类肤色在色彩空间中的分布特征
        hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(face_img, cv2.COLOR_BGR2YCrCb)

        # HSV 肤色范围（亚洲人/高加索人通用）
        hsv_lower = np.array([0, 20, 70], dtype=np.uint8)
        hsv_upper = np.array([30, 170, 255], dtype=np.uint8)
        skin_hsv = cv2.inRange(hsv, hsv_lower, hsv_upper)

        # YCrCb 肤色范围（对光照更鲁棒）
        ycrcb_lower = np.array([0, 133, 77], dtype=np.uint8)
        ycrcb_upper = np.array([255, 180, 130], dtype=np.uint8)
        skin_ycbcr = cv2.inRange(ycrcb, ycrcb_lower, ycrcb_upper)

        # 双空间取交集（更精确）
        skin_mask = cv2.bitwise_and(skin_hsv, skin_ycbcr)

        # 形态学：闭运算填面部小孔（眼、眉、嘴），开运算去孤立噪点
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # 膨胀覆盖头发/耳朵边缘（肤色检测难以覆盖头发）
        # 向上方膨胀更多（头发在头顶），左右适中
        dilate_k = max(5, int(min(w, h) * 0.08))
        kernel_side = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
        skin_mask = cv2.dilate(skin_mask, kernel_side, iterations=2)

        # 额外向上膨胀 3 倍，覆盖头发
        kernel_up = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k * 3))
        skin_mask = cv2.dilate(skin_mask, kernel_up, iterations=1)

        # 保留最大连通域（人像主体），去除背景中误识别的肤色碎片
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_mask, 8)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            skin_mask = np.where(labels == largest, 255, 0).astype(np.uint8)

        # 补充暗色头发：与肤色蒙版相邻的深色区域（亮度 < 80）
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        dark_mask = cv2.inRange(gray, 0, 80)
        # 只取与肤色相邻的深色像素（头发紧贴面部）
        hair_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k * 2, dilate_k * 2))
        skin_dilated_for_hair = cv2.dilate(skin_mask, hair_kernel, iterations=1)
        hair_mask = cv2.bitwise_and(dark_mask, skin_dilated_for_hair)
        skin_mask = cv2.bitwise_or(skin_mask, hair_mask)

        # 高斯羽化
        blur_k = max(3, int(min(w, h) * 0.03))
        if blur_k % 2 == 0: blur_k += 1
        skin_mask = cv2.GaussianBlur(skin_mask, (blur_k, blur_k), 0)

        # 合成
        mask_3ch = skin_mask.astype(np.float32)[:, :, np.newaxis] / 255.0
        white_bg = np.full_like(face_img, 255, dtype=np.float32)
        fg = face_img.astype(np.float32)
        return (fg * mask_3ch + white_bg * (1.0 - mask_3ch)).astype(np.uint8)

    def process_image_to_sketch(self, image_data: bytes,
                                 bg_removal: bool = False) -> PipelineResult:
        """
        处理上传图片：人脸检测 + 裁剪 + (可选背景替换) + 素描生成
        优先使用 AI 流水线（MediaPipe + SegFace），不可用时回退到纯 OpenCV

        Args:
            image_data: 原始图片字节
            bg_removal: 是否将人脸背景替换为纯白
        """
        import cv2
        import numpy as np

        result = PipelineResult(success=False, message="")

        # 1. 解码图片
        img_array = np.frombuffer(image_data, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            result.message = "无法解码图片，请确认上传的是有效的图片文件"
            return result

        if self.is_available_full:
            return self._process_with_ai(img, result, bg_removal=bg_removal)

        if self.has_facewrite_basic:
            return self._process_with_facewrite(img, result, bg_removal=bg_removal)

        return self._process_with_opencv(img, result)

    def _process_with_facewrite(self, img, result: PipelineResult,
                                  bg_removal: bool = False) -> PipelineResult:
        """新版 faceWrite：Haar Cascade 人脸检测 + OpenCV 铅笔素描（不依赖 torch/mediapipe）"""
        import cv2
        import numpy as np

        self._ensure_facewrite_path()
        from Face_Recognition import crop_largest_face

        # 人脸检测（YuNet, OpenCV 5 原生）
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            tmp_path = f.name
        try:
            cv2.imwrite(tmp_path, img)
            face_roi = crop_largest_face(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if face_roi is None:
            # 未检测到人脸，对整个图片做素描
            face_roi = img

        # 背景替换（无论是否检测到人脸，只要开启就执行）
        if bg_removal:
            face_roi = self.remove_background(face_roi)

        _, face_buf = cv2.imencode('.png', face_roi)
        result.intermediate_images['face'] = face_buf.tobytes()

        # OpenCV 铅笔素描（pencilSketch 返回白底黑线，直接阈值即可）
        sketch_gray, _ = cv2.pencilSketch(face_roi, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        _, binary = cv2.threshold(sketch_gray, 127, 255, cv2.THRESH_BINARY)
        binary = cv2.GaussianBlur(binary, (3, 3), 0)
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

        _, sketch_buf = cv2.imencode('.png', binary)
        result.preview_image = sketch_buf.tobytes()
        result.intermediate_images['sketch'] = sketch_buf.tobytes()
        result.success = True
        result.message = "素描生成成功（faceWrite 人脸检测 + OpenCV 素描）"
        if bg_removal:
            result.message += " + 背景替换"
        return result

    def _process_with_ai(self, img, result: PipelineResult,
                           bg_removal: bool = False) -> PipelineResult:
        """完整 AI 流水线：Face_Recognition + MediaPipe SimplePipe（需要 torch）"""
        import cv2
        import numpy as np

        self._ensure_facewrite_path()
        from Face_Recognition import crop_largest_face
        from SimplePipe import draw_face_sketch_from_image

        # 人脸检测（需要临时文件）
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            tmp_path = f.name
        try:
            cv2.imwrite(tmp_path, img)
            face_roi = crop_largest_face(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if face_roi is None:
            result.message = "未检测到人脸，请上传一张正面清晰的人脸照片"
            return result

        # 可选：背景替换为纯白
        if bg_removal:
            face_roi = self.remove_background(face_roi)

        # 编码裁剪人脸（可能已替换背景）
        _, face_buf = cv2.imencode('.png', face_roi)
        result.intermediate_images['face'] = face_buf.tobytes()

        # 生成精细素描
        try:
            sketch_bgr = draw_face_sketch_from_image(face_roi, use_segface=True)
        except Exception as e:
            result.message = f"素描生成失败: {str(e)}"
            return result

        if sketch_bgr is None:
            result.message = "MediaPipe 未检测到人脸特征点，请尝试其他照片"
            return result

        # 转为二值图
        gray = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        _, sketch_buf = cv2.imencode('.png', binary)
        result.preview_image = sketch_buf.tobytes()
        result.intermediate_images['sketch'] = sketch_buf.tobytes()
        result.success = True
        result.message = "AI 素描生成成功"
        if bg_removal:
            result.message += " + 背景替换"
        return result

    def _process_with_opencv(self, img, result: PipelineResult) -> PipelineResult:
        """纯 OpenCV 后备方案：铅笔素描滤镜（无需人脸检测模型）"""
        import cv2
        import numpy as np

        # 直接对整个图片做铅笔素描效果
        h, w = img.shape[:2]
        # 限制尺寸避免处理太慢
        max_size = 800
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        # OpenCV 铅笔素描（pencilSketch 返回白底黑线，直接阈值即可）
        sketch_gray, _ = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        _, binary = cv2.threshold(sketch_gray, 127, 255, cv2.THRESH_BINARY)

        # 轻微模糊去噪
        binary = cv2.GaussianBlur(binary, (3, 3), 0)
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

        _, sketch_buf = cv2.imencode('.png', binary)
        result.preview_image = sketch_buf.tobytes()
        result.intermediate_images['sketch'] = sketch_buf.tobytes()

        # 原图作为"人脸"预览
        _, face_buf = cv2.imencode('.png', img)
        result.intermediate_images['face'] = face_buf.tobytes()

        result.success = True
        result.message = "素描生成成功（OpenCV 铅笔素描模式）"
        return result
    def sketch_to_gcode(self, sketch_bytes: bytes,
                         params: Dict[str, Any] = None) -> PipelineResult:
        """
        将素描图转换为 G-code
        优先使用 faceWrite 的 Pic2Gcode，不可用时回退到纯 OpenCV
        """
        import cv2
        import numpy as np

        result = PipelineResult(success=False, message="")

        p = {
            'machine_width': self.config.machine_width,
            'machine_height': self.config.machine_height,
            'safe_z': self.config.safe_z,
            'work_z': self.config.work_z,
            'feedrate': self.config.feedrate,
            'plunge_rate': self.config.plunge_rate,
            'min_contour_area': self.config.min_contour_area,
            'simplify_epsilon': self.config.simplify_epsilon,
        }
        if params:
            p.update(params)

        # 解码素描图
        img_array = np.frombuffer(sketch_bytes, dtype=np.uint8)
        sketch_img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        if sketch_img is None:
            result.message = "无法解码素描图片"
            return result

        if self.is_available_full:
            return self._gcode_with_pic2gcode(sketch_img, p, result)

        if self.has_facewrite_basic:
            return self._gcode_with_pic2gcode(sketch_img, p, result)

        return self._gcode_with_opencv(sketch_img, p, result)

    def _gcode_with_pic2gcode(self, sketch_img, p, result):
        """使用 faceWrite Pic2Gcode 模块生成 G-code"""
        import os, tempfile

        self._ensure_facewrite_path()
        from Pic2Gcode import sketch_to_gcode

        with tempfile.NamedTemporaryFile(suffix='.gcode', mode='w', delete=False) as f:
            gcode_path = f.name

        try:
            sketch_to_gcode(
                sketch_img=sketch_img,
                output_path=gcode_path,
                machine_width=p['machine_width'],
                machine_height=p['machine_height'],
                safe_z=p['safe_z'],
                work_z=p['work_z'],
                feedrate=p['feedrate'],
                plunge_rate=p['plunge_rate'],
                min_contour_area=p['min_contour_area'],
                simplify_epsilon=p['simplify_epsilon'],
            )
            with open(gcode_path, 'r', encoding='utf-8') as f:
                gcode_text = f.read()
            result.gcode = gcode_text
            result.success = True
            result.message = f"G-code 生成成功 ({len(gcode_text)} 字符)"
        except Exception as e:
            result.message = f"G-code 生成失败: {str(e)}"
        finally:
            if os.path.exists(gcode_path):
                os.unlink(gcode_path)
        return result

    def _gcode_with_opencv(self, sketch_img, p, result):
        """纯 OpenCV G-code 生成：轮廓检测 → G0/G1 指令"""
        import cv2
        import numpy as np

        h, w = sketch_img.shape[:2]
        safe_z = p['safe_z']
        work_z = p['work_z']
        feedrate = p['feedrate']
        plunge_rate = p['plunge_rate']
        min_area = p['min_contour_area']
        eps = p['simplify_epsilon']
        scale_x = p['machine_width'] / w
        scale_y = p['machine_height'] / h

        # 反转（白底黑线 → 黑底白线），findContours 需要白色前景
        _, binary = cv2.threshold(sketch_img, 127, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > min_area]

        if not valid:
            result.message = "素描图中未找到有效轮廓，请尝试更清晰的图片"
            return result

        lines = ['; robotWriter G-code (OpenCV contour mode)',
                 f'; contours: {len(valid)}, image: {w}x{h}',
                 'G21 ; mm', 'G90 ; absolute',
                 f'G0 Z{safe_z:.2f} F{plunge_rate}']

        for cnt in valid:
            if eps > 0:
                epsilon = 0.001 * cv2.arcLength(cnt, True)
                cnt = cv2.approxPolyDP(cnt, epsilon, True)

            first = cnt[0][0]
            sx = first[0] * scale_x
            sy = (h - first[1]) * scale_y

            lines.append(f'G0 X{sx:.3f} Y{sy:.3f}')
            lines.append(f'G1 Z{work_z:.3f} F{plunge_rate}')
            lines.append(f'G1 F{feedrate}')

            for pt in cnt[1:]:
                x = pt[0][0] * scale_x
                y = (h - pt[0][1]) * scale_y
                lines.append(f'G1 X{x:.3f} Y{y:.3f}')

            lines.append(f'G0 Z{safe_z:.2f}')

        lines.append(f'G0 Z{safe_z:.2f}')
        lines.append('G0 X0 Y0')
        gcode_text = '\n'.join(lines)

        result.gcode = gcode_text
        result.success = True
        result.message = f"G-code ready: {len(valid)} contours, {len(gcode_text)} chars (OpenCV mode)"
        return result

    def run_full_pipeline(self, image_data: bytes,
                           params: Dict[str, Any] = None,
                           bg_removal: bool = False) -> PipelineResult:
        """
        一键运行完整流水线：人脸照片 → G-code

        Args:
            image_data: 原始图片字节数据
            params: G-code 参数覆盖
            bg_removal: 是否将人脸背景替换为纯白

        Returns:
            PipelineResult 包含中间图和最终 G-code
        """
        # Step 1: 人脸 → 素描
        sketch_result = self.process_image_to_sketch(image_data, bg_removal=bg_removal)
        if not sketch_result.success:
            return sketch_result

        # Step 2: 素描 → G-code
        sketch_bytes = sketch_result.intermediate_images.get('sketch')
        if not sketch_bytes:
            return PipelineResult(success=False, message="素描数据丢失")

        gcode_result = self.sketch_to_gcode(sketch_bytes, params)

        # 合并结果：保留素描预览图和中间图片
        gcode_result.preview_image = sketch_result.preview_image
        gcode_result.intermediate_images = sketch_result.intermediate_images
        return gcode_result
