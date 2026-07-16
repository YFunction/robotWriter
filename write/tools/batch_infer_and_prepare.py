#!/usr/bin/env python3
"""
批量处理汉字图片：Phase 2 推理 + 转换为 RL 精调格式
用法:
  1. 先做推理:
     python batch_infer_and_prepare.py --mode infer --model new_train_phase_2

  2. 再做转换:
     python batch_infer_and_prepare.py --mode convert

  3. 一步完成（推理+转换）:
     python batch_infer_and_prepare.py --mode all --model new_train_phase_2
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image

# ============================================================
# 配置
# ============================================================
IMAGE_DIR = r"d:\write\datasets\chinese\2000\train_set_2000"
TOOLS_DIR = r"d:\write\seq_extract\tools"
SAMPLING_SEQ_DIR = r"d:\write\outputs\sampling\seq_data"

RL_TRAIN_OUT = r"d:\write\rl_finetune\data\mydata\train_data"
RL_TEST_OUT  = r"d:\write\rl_finetune\data\mydata\test_data"

TRAIN_TXT = r"d:\write\datasets\chinese\2000\train.txt"
VAL_TXT   = r"d:\write\datasets\chinese\2000\val.txt"

GRAPH_WIDTH = 256  # RL 画布大小


def load_split(txt_path):
    """读取 train/val 划分"""
    if not os.path.exists(txt_path):
        return set()
    with open(txt_path, "r") as f:
        return set(int(line.strip()) for line in f if line.strip())


def run_inference_on_all(model_name="new_train_phase_2", max_images=None):
    """对 IMAGE_DIR 中所有 PNG 做 Phase 2 推理，输出到 tools/ 和 sampling/"""
    import subprocess

    png_files = sorted(
        [f for f in os.listdir(IMAGE_DIR) if f.endswith(".png")],
        key=lambda x: int(x.replace(".png", ""))
    )

    if max_images:
        png_files = png_files[:max_images]

    total = len(png_files)
    print(f"共 {total} 张图片待处理")
    print("=" * 50)

    for i, png_file in enumerate(png_files):
        png_path = os.path.join(IMAGE_DIR, png_file)
        print(f"[{i+1}/{total}] 处理: {png_file}")

        cmd = [
            sys.executable, "test.py",
            "--model", model_name,
            "--input", png_path,
            "--sample", "1"
        ]
        result = subprocess.run(
            cmd, cwd=r"d:\write\seq_extract",
            capture_output=True, text=True,
            timeout=600  # 每张最多 10 分钟
        )
        if result.returncode != 0:
            print(f"  ✗ 错误: {result.stderr[-200:]}")
        else:
            # 检查输出文件
            base = png_file.replace(".png", "")
            npz_path = os.path.join(TOOLS_DIR, base + ".npz")
            if os.path.exists(npz_path):
                print(f"  ✓ 已保存: {npz_path}")
            else:
                print(f"  ⚠ 未找到输出文件")

    print(f"\n完成! 处理了 {total} 张图片")
    print(f"npz 文件位置: {TOOLS_DIR}")


def convert_npz_to_rl_format():
    """
    将 tools/ 下的 npz 文件转换为 RL 格式
    - train 数据 → RL_TRAIN_OUT/{idx}.npy + {idx}.png
    - val 数据   → RL_TEST_OUT/{idx}.npy + {idx}.png
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rl_finetune', 'Callienv', 'envs'))
    try:
        import skel_utils
    except ImportError:
        print("错误: 无法导入 skel_utils，请确认 Callienv 已安装")
        print("pip install -e rl_finetune/Callienv")
        return

    train_set = load_split(TRAIN_TXT)
    val_set = load_split(VAL_TXT)

    os.makedirs(RL_TRAIN_OUT, exist_ok=True)
    os.makedirs(RL_TEST_OUT, exist_ok=True)

    npz_files = sorted(
        [f for f in os.listdir(TOOLS_DIR) if f.endswith('.npz') and not f.startswith('1')],
        key=lambda x: int(x.replace('.npz', '')) if x.replace('.npz', '').isdigit() else 0
    )

    train_count = 0
    val_count = 0
    skip_count = 0

    for npz_file in npz_files:
        try:
            idx = int(npz_file.replace('.npz', ''))
        except ValueError:
            skip_count += 1
            continue

        npz_path = os.path.join(TOOLS_DIR, npz_file)
        png_src = os.path.join(IMAGE_DIR, f"{idx}.png")

        if not os.path.exists(png_src):
            print(f"  [SKIP] {npz_file}: 找不到对应的 PNG")
            skip_count += 1
            continue

        # 加载并转换 npz → npy
        try:
            data = np.load(npz_path, allow_pickle=True)
            strokes_data = data['strokes_data']
            init_cursors = data['init_cursors']
            image_size = int(data['image_size'])
            round_length = list(data['round_length'])

            global_points = skel_utils.make_global_nplist(
                strokes_data, init_cursors, image_size, round_length,
                cursor_type='next', min_window_size=32, raster_size=128,
            )
            global_array = np.array(global_points)  # (N, 7)

            # 缩放到 GRAPH_WIDTH
            scale = GRAPH_WIDTH / image_size
            global_array[:, 1:] *= scale
        except Exception as e:
            print(f"  [SKIP] {npz_file}: npz 转换失败 ({e})")
            skip_count += 1
            continue

        # 确定目标目录
        if train_set and idx in train_set:
            out_dir = RL_TRAIN_OUT
            train_count += 1
        elif val_set and idx in val_set:
            out_dir = RL_TEST_OUT
            val_count += 1
        else:
            # 没有 split 文件时，85% train, 15% val
            if idx % 100 < 85:
                out_dir = RL_TRAIN_OUT
                train_count += 1
            else:
                out_dir = RL_TEST_OUT
                val_count += 1

        # 保存 npy
        npy_save = os.path.join(out_dir, f"{idx}.npy")
        np.save(npy_save, global_array)

        # 复制并缩放 PNG
        png_dst = os.path.join(out_dir, f"{idx}.png")
        img = Image.open(png_src).convert('L').resize(
            (GRAPH_WIDTH, GRAPH_WIDTH), Image.LANCZOS
        )
        img.save(png_dst)

        if (train_count + val_count) % 100 == 0:
            print(f"  已处理 {train_count + val_count} 对...")

    print(f"\n转换完成!")
    print(f"  train: {train_count} 对 → {RL_TRAIN_OUT}")
    print(f"  val:   {val_count} 对 → {RL_TEST_OUT}")
    print(f"  跳过: {skip_count}")


def main():
    parser = argparse.ArgumentParser(description="批量推理 + RL 数据准备")
    parser.add_argument('--mode', type=str, default='convert',
                        choices=['infer', 'convert', 'all'],
                        help='infer=推理, convert=转换, all=全部')
    parser.add_argument('--model', type=str, default='new_train_phase_2',
                        help='Phase 2 模型名')
    parser.add_argument('--max', type=int, default=None,
                        help='最多处理图片数 (测试用)')
    args = parser.parse_args()

    if args.mode in ('infer', 'all'):
        run_inference_on_all(args.model, args.max)

    if args.mode in ('convert', 'all'):
        convert_npz_to_rl_format()


if __name__ == "__main__":
    main()
