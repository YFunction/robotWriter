import cv2
import sys
import os

def crop_largest_face(image_path):
    """
    检测图片中最大的人脸，并返回裁剪后的人脸图像 (BGR)。
    如果未检测到人脸，返回 None。
    """
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    img = cv2.imread(image_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return None
    # 选择面积最大的脸
    largest = max(faces, key=lambda rect: rect[2] * rect[3])
    x, y, w, h = largest

    # 按人脸大小按比例扩展裁剪框，确保包含头发、耳朵和部分肩膀
    pad_x = int(w * 0.35)   # 左右各扩展 35%
    pad_y_top = int(h * 0.50)   # 上方扩展 50%（留出额头和头发空间）
    pad_y_bottom = int(h * 0.40)  # 下方扩展 40%（留出下巴和部分颈部）
    img_h, img_w = img.shape[:2]

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y_top)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y_bottom)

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