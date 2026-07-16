"""
渲染楷书汉字图片，用于训练 CalliRewrite

用法:
    python render_chinese.py --chars "永和九年岁在癸丑" --output datasets/chinese/
    python render_chinese.py --chars-file chars.txt --output datasets/chinese/ --count 200
"""

import argparse
import os
from PIL import Image, ImageDraw, ImageFont


def get_chinese_font(size=256):
    """获取系统楷体字体，降级到其他中文字体"""
    candidates = [
        "C:/Windows/Fonts/simkai.ttf",      # 楷体
        "C:/Windows/Fonts/STKAITI.TTF",     # 华文楷体
        "C:/Windows/Fonts/kaiti.ttf",
        "C:/Windows/Fonts/simsun.ttc",       # 宋体（降级）
        "C:/Windows/Fonts/msyh.ttc",         # 微软雅黑（降级）
        "C:/Windows/Fonts/simhei.ttf",       # 黑体（降级）
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    # 尝试系统默认
    try:
        return ImageFont.truetype("simkai.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_char(char, font, img_size=256, pad_ratio=0.1):
    """
    渲染单个汉字为白底黑字图片。
    
    返回: PIL Image, (L mode)
    """
    # 测量字符大小
    bbox = font.getbbox(char)
    char_w = bbox[2] - bbox[0]
    char_h = bbox[3] - bbox[1]

    if char_w == 0 or char_h == 0:
        return None

    # 画布：正方形，留 pad
    canvas_size = int(max(char_w, char_h) * (1 + 2 * pad_ratio))
    canvas_size = max(canvas_size, img_size)

    img = Image.new('L', (canvas_size, canvas_size), 255)  # 白底
    draw = ImageDraw.Draw(img)

    # 居中
    x = (canvas_size - char_w) // 2 - bbox[0]
    y = (canvas_size - char_h) // 2 - bbox[1]
    draw.text((x, y), char, fill=0, font=font)  # 黑字

    # 缩放到目标尺寸
    img = img.resize((img_size, img_size), Image.LANCZOS)
    return img


def main():
    parser = argparse.ArgumentParser(description="渲染楷书汉字")
    parser.add_argument('--chars', type=str, default="永和九年岁在癸丑暮春之初会于会稽山阴之兰亭",
                        help='要渲染的汉字（直接输入）')
    parser.add_argument('--chars-file', type=str, default=None,
                        help='汉字列表文件（每行一个或多个汉字）')
    parser.add_argument('--font-size', type=int, default=200,
                        help='字体大小（像素）, default=200')
    parser.add_argument('--img-size', type=int, default=256,
                        help='输出图片尺寸, default=256')
    parser.add_argument('--output', '-o', type=str, default='./datasets/chinese/',
                        help='输出目录')
    parser.add_argument('--count', type=int, default=0,
                        help='限制渲染数量, 0=全部')
    parser.add_argument('--split', type=float, default=0.85,
                        help='训练集比例, default=0.85')
    args = parser.parse_args()

    # 收集字符
    chars = list(args.chars)
    if args.chars_file and os.path.exists(args.chars_file):
        with open(args.chars_file, 'r', encoding='utf-8') as f:
            chars.extend(list(f.read().replace('\n', '').replace('\r', '').replace(' ', '')))

    # 去重
    seen = set()
    unique_chars = []
    for c in chars:
        if c not in seen and c.strip() and '\u4e00' <= c <= '\u9fff':
            seen.add(c)
            unique_chars.append(c)

    if args.count > 0:
        unique_chars = unique_chars[:args.count]

    print(f"Rendering {len(unique_chars)} unique Chinese characters")
    print(f"Font size: {args.font_size}, Image size: {args.img_size}")

    # 加载字体
    font = get_chinese_font(args.font_size)
    print(f"Font: {font.path if hasattr(font, 'path') else 'default'}")

    # 输出目录
    img_dir = os.path.join(args.output, '2000', 'train_set_2000')
    os.makedirs(img_dir, exist_ok=True)

    # 渲染
    rendered = []
    for i, char in enumerate(unique_chars):
        img = render_char(char, font, args.img_size)
        if img is None:
            print(f"  [{i+1}] '{char}' SKIP (no bbox)")
            continue

        filepath = os.path.join(img_dir, f'{i+1}.png')
        img.save(filepath)
        rendered.append(i + 1)

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(unique_chars)}] rendered")

    # 生成 train.txt / val.txt
    split_idx = int(len(rendered) * args.split)
    train_ids = rendered[:split_idx]
    val_ids = rendered[split_idx:]

    base_dir = os.path.join(args.output, '2000')
    with open(os.path.join(base_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(str(x) for x in train_ids))
    with open(os.path.join(base_dir, 'val.txt'), 'w') as f:
        f.write('\n'.join(str(x) for x in val_ids))

    print(f"\nDone! {len(rendered)} images saved to {img_dir}")
    print(f"  Train: {len(train_ids)}, Val: {len(val_ids)}")
    print(f"  train.txt & val.txt saved to {base_dir}")
    print(f"\nNext: cd seq_extract && python train_phase_2.py (with FLAGS.dataset_dir='../datasets')")


if __name__ == '__main__':
    main()
