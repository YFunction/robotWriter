#!/usr/bin/env python3
"""
批量推理 + RL数据转换（一步完成）
用法: python batch_all.py --max 10  (测试用, 先跑10张)
      python batch_all.py           (全部2000张)
"""

import os
import sys
import numpy as np
from PIL import Image

# 路径配置
IMAGE_DIR = r"d:\write\datasets\chinese\2000\train_set_2000"
TOOLS_DIR = r"d:\write\seq_extract\tools"
RL_TRAIN_OUT = r"d:\write\rl_finetune\data\mydata\train_data"
RL_TEST_OUT  = r"d:\write\rl_finetune\data\mydata\test_data"
TRAIN_TXT = r"d:\write\datasets\chinese\2000\train.txt"
VAL_TXT   = r"d:\write\datasets\chinese\2000\val.txt"
GRAPH_WIDTH = 256

os.makedirs(TOOLS_DIR, exist_ok=True)
os.makedirs(RL_TRAIN_OUT, exist_ok=True)
os.makedirs(RL_TEST_OUT, exist_ok=True)

# 加载划分
def load_split(txt_path):
    if not os.path.exists(txt_path):
        return set()
    with open(txt_path, "r") as f:
        return set(int(line.strip()) for line in f if line.strip())


def run_batch_inference(max_images=None):
    """直接调用 test_vectorization 做批量推理"""
    sys.path.insert(0, r"d:\write\seq_extract")
    os.chdir(r"d:\write\seq_extract")

    from test_vectorization import main as infer_one

    png_files = sorted(
        [f for f in os.listdir(IMAGE_DIR) if f.endswith(".png")],
        key=lambda x: int(x.replace(".png", ""))
    )
    if max_images:
        png_files = png_files[:max_images]

    total = len(png_files)
    success = 0

    for i, png_file in enumerate(png_files):
        idx = int(png_file.replace(".png", ""))
        npz_path = os.path.join(TOOLS_DIR, f"{idx}.npz")

        # 跳过已处理的
        if os.path.exists(npz_path):
            print(f"[{i+1}/{total}] 跳过 (已存在): {png_file}")
            success += 1
            continue

        png_path = os.path.join(IMAGE_DIR, png_file)
        print(f"[{i+1}/{total}] 推理: {png_file} ...", end=" ", flush=True)

        try:
            infer_one('new_train_phase_2', png_path, 1)
            if os.path.exists(npz_path):
                print("✓")
                success += 1
            else:
                print("✗ (未生成文件)")
        except Exception as e:
            print(f"✗ ({e})")

    print(f"\n推理完成: {success}/{total}")


def convert_to_rl_format():
    """将 npz 文件转换为 RL 格式的 npy + png"""
    sys.path.insert(0, os.path.join(
        r"d:\write\rl_finetune", "Callienv", "envs"
    ))
    import skel_utils

    train_set = load_split(TRAIN_TXT)
    val_set = load_split(VAL_TXT)

    npz_files = sorted(
        [f for f in os.listdir(TOOLS_DIR) if f.endswith('.npz')],
        key=lambda x: int(x.replace('.npz', '')) if x.replace('.npz', '').isdigit() else 0
    )

    tc = vc = sk = 0
    train_counter = 0
    val_counter = 0
    
    for npz_file in npz_files:
        try:
            idx = int(npz_file.replace('.npz', ''))
        except ValueError:
            sk += 1; continue

        npz_path = os.path.join(TOOLS_DIR, npz_file)
        png_src = os.path.join(IMAGE_DIR, f"{idx}.png")
        if not os.path.exists(png_src):
            sk += 1; continue

        try:
            data = np.load(npz_path, allow_pickle=True)
            strokes = data['strokes_data']
            init_c = data['init_cursors']
            img_sz = int(data['image_size'])
            rlen = list(data['round_length'])

            global_pts = skel_utils.make_global_nplist(
                strokes, init_c, img_sz, rlen,
                cursor_type='next', min_window_size=32, raster_size=128
            )
            arr = np.array(global_pts)
            scale = GRAPH_WIDTH / img_sz
            arr[:, 1:] *= scale

            # 修复 pen_state: Phase 2 输出全为1，需要按 round 交替
            # round_length 记录每轮段数，每轮第一段 pen=1，其余 pen=0
            fixed = []
            offset = 0
            for rl in rlen:
                if offset < len(arr):
                    seg = arr[offset:offset+int(rl)].copy()
                    if len(seg) > 0:
                        seg[0, 0] = 1.0        # 新笔画起点
                        seg[1:, 0] = 0.0        # 续笔画
                    fixed.append(seg)
                offset += int(rl)
            arr = np.concatenate(fixed, axis=0) if fixed else arr
        except Exception as e:
            sk += 1; continue

        # 确定目标目录，使用连续索引（从0开始）
        if idx in train_set:
            out_dir, new_idx = RL_TRAIN_OUT, train_counter
            train_counter += 1
            tc += 1
        elif idx in val_set:
            out_dir, new_idx = RL_TEST_OUT, val_counter
            val_counter += 1
            vc += 1
        else:
            if idx % 100 < 85:
                out_dir, new_idx = RL_TRAIN_OUT, train_counter
                train_counter += 1; tc += 1
            else:
                out_dir, new_idx = RL_TEST_OUT, val_counter
                val_counter += 1; vc += 1

        np.save(os.path.join(out_dir, f"{new_idx}.npy"), arr)
        img = Image.open(png_src).convert('L').resize(
            (GRAPH_WIDTH, GRAPH_WIDTH), Image.LANCZOS
        )
        img.save(os.path.join(out_dir, f"{new_idx}.png"))

        if (tc + vc) % 100 == 0:
            print(f"  已转换 {tc + vc} 对...")

    print(f"\n转换完成! train={tc}, val={vc}, skip={sk}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--max', type=int, default=None, help='最多处理图片数')
    p.add_argument('--convert-only', action='store_true', help='只做转换')
    args = p.parse_args()

    if not args.convert_only:
        run_batch_inference(args.max)

    convert_to_rl_format()
    print("\n全部完成!")
