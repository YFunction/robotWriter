"""
数据准备脚本：将 Phase 1 输出 (.npz) 转换为 Phase 2 输入 (.npy + .png)

用法:
    python prepare_phase2_data.py --npz-dir ../tools/ --png-dir ../seq_extract/sample_inputs/clean_line_drawings/ --output-dir ../rl_finetune/data/mydata/ --mode train

输出:
    output_dir/
    ├── 0.npy
    ├── 0.png
    ├── 1.npy
    ...
"""

import numpy as np
import os
import sys
import argparse
from PIL import Image

# 添加父目录到路径，以便导入 skel_utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rl_finetune', 'Callienv', 'envs'))
import skel_utils


def npz_to_npy(npz_path, graph_width=256):
    """
    将 Phase 1 的 .npz 文件转换为 Phase 2 的 .npy 格式。

    .npz: strokes_data (N,7), init_cursors, image_size, round_length
    .npy: (M, 7) — [pen_state, x0, y0, x1, y1, x2, y2] in pixel coords
    """
    data = np.load(npz_path, allow_pickle=True)
    strokes_data = data['strokes_data']
    init_cursors = data['init_cursors']
    image_size = int(data['image_size'])
    round_length = list(data['round_length'])

    # 转为全局贝塞尔坐标
    global_points = skel_utils.make_global_nplist(
        strokes_data, init_cursors, image_size, round_length,
        cursor_type='next', min_window_size=32, raster_size=128,
    )
    # global_points: list of (7,) arrays

    global_array = np.array(global_points)  # (N, 7)

    # 缩放到 graph_width
    scale = graph_width / image_size
    global_array[:, 1:] *= scale  # 坐标缩放

    return global_array


def prepare_png(png_path, output_size=256):
    """加载并缩放 PNG 到指定大小"""
    img = Image.open(png_path).convert('L')  # 灰度
    img = img.resize((output_size, output_size), Image.LANCZOS)
    return img


def main():
    parser = argparse.ArgumentParser(description="准备 Phase 2 训练/测试数据")
    parser.add_argument('--npz-dir', type=str, required=True,
                        help='Phase 1 输出的 .npz 文件目录')
    parser.add_argument('--png-dir', type=str, required=True,
                        help='对应的原始 .png 图片目录')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--graph-width', type=int, default=256,
                        help='Phase 2 画布大小, default=256')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'test'],
                        help='输出到 train_data 还是 test_data')
    args = parser.parse_args()

    # 查找匹配的 .npz 和 .png 文件
    npz_files = sorted([f for f in os.listdir(args.npz_dir) if f.endswith('.npz')])
    
    output_subdir = os.path.join(args.output_dir, f'{args.mode}_data')
    os.makedirs(output_subdir, exist_ok=True)

    count = 0
    for npz_name in npz_files:
        base_name = npz_name.replace('.npz', '')

        # 尝试匹配 PNG
        png_name = None
        for ext in ['.png', '.PNG', '.jpg', '.jpeg']:
            candidate = base_name + ext
            if os.path.exists(os.path.join(args.png_dir, candidate)):
                png_name = candidate
                break

        if png_name is None:
            print(f"  [SKIP] {npz_name}: 找不到匹配的 PNG 图片")
            continue

        npz_path = os.path.join(args.npz_dir, npz_name)
        png_path = os.path.join(args.png_dir, png_name)

        try:
            # 转换 npz → npy
            npy_data = npz_to_npy(npz_path, args.graph_width)
            npy_out = os.path.join(output_subdir, f'{count}.npy')
            np.save(npy_out, npy_data)

            # 复制并缩放 PNG
            img = prepare_png(png_path, args.graph_width)
            png_out = os.path.join(output_subdir, f'{count}.png')
            img.save(png_out)

            print(f"  [{count}] {base_name}: {npy_data.shape[0]} strokes → {count}.npy / {count}.png")
            count += 1

        except Exception as e:
            print(f"  [ERROR] {npz_name}: {e}")

    print(f"\nDone! {count} pairs saved to {output_subdir}")
    print(f"  train_env_num / test_env_num must divide {count}")


if __name__ == '__main__':
    main()
