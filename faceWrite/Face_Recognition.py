import cv2
import sys
import os
import numpy as np

# YuNet 模型路径
_YUNET_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'face_detection_yunet_2023mar.onnx')

# 全局人脸检测器单例（延迟初始化）
_face_detector = None


def _get_detector():
    """获取或初始化 YuNet 人脸检测器"""
    global _face_detector
    if _face_detector is None:
        if not os.path.exists(_YUNET_MODEL):
            raise RuntimeError(f"YuNet 模型文件不存在: {_YUNET_MODEL}")
        _face_detector = cv2.FaceDetectorYN_create(
            _YUNET_MODEL, "", (320, 320), score_threshold=0.7,
            nms_threshold=0.3, top_k=5000
        )
    return _face_detector


def crop_largest_face(image_path):
    """
    检测图片中最大的人脸，并返回裁剪后的人脸图像 (BGR)。
    如果未检测到人脸，返回 None。
    使用 OpenCV FaceDetectorYN (YuNet) 进行检测。
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    h, w = img.shape[:2]

    # 使用 YuNet 检测人脸
    detector = _get_detector()
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)

    if faces is None or len(faces) == 0:
        return None

    # faces: N x [x, y, w, h, ..., landmarks...]
    # 选择面积最大的人脸
    largest_idx = np.argmax(faces[:, 2] * faces[:, 3])
    face = faces[largest_idx]
    x, y, w_face, h_face = int(face[0]), int(face[1]), int(face[2]), int(face[3])

    # 确保坐标在图像范围内
    x = max(0, x)
    y = max(0, y)
    w_face = min(w_face, w - x)
    h_face = min(h_face, h - y)

    # 按人脸大小按比例扩展裁剪框，确保包含头发、耳朵和部分肩膀
    pad_x = int(w_face * 0.35)   # 左右各扩展 35%
    pad_y_top = int(h_face * 0.50)   # 上方扩展 50%（留出额头和头发空间）
    pad_y_bottom = int(h_face * 0.40)  # 下方扩展 40%（留出下巴和部分颈部）
    img_h, img_w = img.shape[:2]

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y_top)
    x2 = min(img_w, x + w_face + pad_x)
    y2 = min(img_h, y + h_face + pad_y_bottom)

    return img[y1:y2, x1:x2]

def main():
    # 原有的命令行入口保持不变
    if len(sys.argv) != 2:
        print("用法: python script.py <图片路径>")
        sys.exit(1)
    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"错误: 文件 '{image_path}' 不存在")
        sys.exit(1)
    face_roi = crop_largest_face(image_path)
    if face_roi is None:
        print("未检测到人脸")
        return
    base, ext = os.path.splitext(image_path)
    output_path = base + "_processed" + ext
    cv2.imwrite(output_path, face_roi)
    print(f"已保存人脸至 '{output_path}'")

if __name__ == "__main__":
    main()