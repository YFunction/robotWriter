# run_single.py
import os
import sys
import time
import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from network import get_model

# 全局模型和变换
_model = None
_device = None
_transform = None
_color_map = None


def _init_model(device='cuda'):
    """初始化 SegFace 模型（单例模式）"""
    global _model, _device, _transform, _color_map

    if _model is not None:
        return

    print("[SegFace] 正在加载模型...")
    _device = device if torch.cuda.is_available() else 'cpu'

    # 使用基于文件位置的绝对路径，确保从任意工作目录调用都能找到模型
    _base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(_base_dir, "weights", "mobilenet_celeba_512", "model_299.pt")

    # model_path = "./weights/efficientnet_celeba_512/model_299.pt"
    # model_path = "./weights/mobilenet_celeba_512/model_299.pt"

    # _model = get_model('segface_celeb', 512, 'efficientnet').to(_device)
    _model = get_model('segface_celeb', 512, 'mobilenet').to(_device)

    checkpoint = torch.load(model_path, map_location=_device)

    # 尝试加载权重
    loaded = False
    for key in ['state_dict_backbone', 'model_state_dict', 'state_dict', 'model']:
        if key in checkpoint:
            try:
                _model.load_state_dict(checkpoint[key], strict=False)
                loaded = True
                break
            except:
                continue
    if not loaded:
        _model.load_state_dict(checkpoint, strict=False)

    _model.eval()

    _transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # CelebAMask-HQ 颜色映射（仅用于参考）
    _color_map = np.array([
        [0, 0, 0],  # 0: 背景
        [204, 0, 0],  # 1: 皮肤
        [76, 153, 0],  # 2: 鼻子
        [204, 204, 0],  # 3: 眼镜
        [51, 51, 255],  # 4: 左眼
        [204, 0, 204],  # 5: 右眼
        [0, 255, 255],  # 6: 左眉
        [255, 204, 204],  # 7: 右眉
        [102, 51, 0],  # 8: 左耳
        [255, 0, 0],  # 9: 右耳
        [0, 102, 204],  # 10: 嘴内部
        [204, 204, 0],  # 11: 上唇
        [0, 0, 153],  # 12: 下唇
        [0, 153, 0],  # 13: 头发
        [153, 76, 0],  # 14: 帽子
        [102, 102, 153],  # 15: 耳环
        [153, 0, 51],  # 16: 项链
        [102, 0, 102],  # 17: 颈部
        [0, 102, 102],  # 18: 衣服
    ], dtype=np.uint8)

    print(f"[SegFace] 模型加载完成，设备: {_device}")


# run_single.py 中的 get_segface_mask 函数修改部分

def get_segface_mask(image_bgr, device='cuda'):
    """
    输入 BGR 图像（numpy array），返回分割 mask（与输入图像同尺寸的整数类别图）。
    若失败返回 None。
    """
    global _model, _device, _transform

    try:
        if _model is None:
            _init_model(device)

        # 确保输入是有效的 numpy 数组
        if not isinstance(image_bgr, np.ndarray):
            print("[错误] 输入必须是 numpy 数组")
            return None

        # 确保是 uint8 类型
        if image_bgr.dtype != np.uint8:
            image_bgr = image_bgr.astype(np.uint8)

        # 转为 RGB
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # 确保数组是连续的（使用正确的 flags 访问方式）
        if not img_rgb.flags.c_contiguous:
            img_rgb = np.ascontiguousarray(img_rgb)

        # 转为 PIL 图像 - 明确指定 dtype
        pil_img = Image.fromarray(img_rgb.astype(np.uint8), mode='RGB')
        orig_size = pil_img.size

        # 预处理
        img_tensor = _transform(pil_img).unsqueeze(0).to(_device)

        # 推理
        with torch.no_grad():
            output = _model(img_tensor, labels=None, dataset='celebamask_hq')
            pred = output.argmax(dim=1).squeeze().cpu().numpy()

        # 调整回原始尺寸
        pred = cv2.resize(pred, orig_size, interpolation=cv2.INTER_NEAREST)
        return pred

    except Exception as e:
        print(f"[SegFace] 推理失败: {e}")
        return None


def test_single_image():
    """原有的测试函数（保持不变，仅作示例）"""
    print("=" * 50)
    print("SegFace 单张图片推理")
    print("=" * 50)

    # 初始化模型
    _init_model()

    image_path = "test_face_1.png"
    if not os.path.exists(image_path):
        print(f"错误：找不到测试图片 {image_path}")
        return

    img = cv2.imread(image_path)
    mask = get_segface_mask(img)

    # 保存彩色结果
    colored = _color_map[mask]
    cv2.imwrite("output_segface.png", cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
    print("结果已保存至 output_segface.png")


if __name__ == "__main__":
    test_single_image()