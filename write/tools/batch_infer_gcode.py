#!/usr/bin/env python3
"""
批量 RL 推理 + 转 G-code
用法:
  python batch_infer_gcode.py                    # 处理全部 test_data
  python batch_infer_gcode.py --max 10           # 只处理前10张
  python batch_infer_gcode.py --idx 0 5 10       # 指定图片索引
"""

import os
import sys
import argparse
import subprocess

# ============================================================
# 配置
# ============================================================
RL_DIR = r"d:\write\rl_finetune"
MODEL_PATH = r"result/models/demo/checkpoint_epoch3.pth"
DATA_DIR = r"data/mydata/test_data"
OUTPUT_DIR = r"result/chinese_inference"
TOOL = "brush"
TOOL_PROPERTY = r"tool_property/brush.json"
ALPHA = "0.04"  # G-code 缩放系数


def run_cmd(cmd, desc=""):
    """运行命令并显示输出"""
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"  {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=RL_DIR)
    if result.returncode != 0:
        print(f"  ✗ 失败 (code={result.returncode})")
        return False
    print(f"  ✓ 完成")
    return True


def main():
    parser = argparse.ArgumentParser(description="批量 RL 推理 + G-code 转换")
    parser.add_argument('--max', type=int, default=None, help='最多处理数量')
    parser.add_argument('--idx', type=int, nargs='+', default=None, help='指定索引')
    parser.add_argument('--model', type=str, default=MODEL_PATH, help='模型路径')
    parser.add_argument('--alpha', type=str, default=ALPHA, help='G-code缩放')
    parser.add_argument('--skip-gcode', action='store_true', help='跳过G-code转换')
    args = parser.parse_args()

    data_abs = os.path.join(RL_DIR, DATA_DIR)
    png_files = sorted(
        [f for f in os.listdir(data_abs) if f.endswith('.png')],
        key=lambda x: int(x.replace('.png', ''))
    )

    # 筛选
    if args.idx:
        selected = [f"{i}.png" for i in args.idx if f"{i}.png" in set(png_files)]
    elif args.max:
        selected = png_files[:args.max]
    else:
        selected = png_files

    total = len(selected)
    os.makedirs(os.path.join(RL_DIR, OUTPUT_DIR), exist_ok=True)

    success = 0
    for i, png_file in enumerate(selected):
        idx = png_file.replace('.png', '')
        png_path = os.path.join(DATA_DIR, png_file)
        npy_path = os.path.join(DATA_DIR, f"{idx}.npy")

        if not os.path.exists(os.path.join(RL_DIR, npy_path)):
            print(f"[{i+1}/{total}] 跳过 {idx}: 无 .npy 文件")
            continue

        # Step 1: RL 推理
        infer_cmd = [
            sys.executable, "infer_rl.py",
            "--model", args.model,
            "--image", png_path,
            "--skel", npy_path,
            "--tool", TOOL,
            "--tool-property", TOOL_PROPERTY,
            "--output", OUTPUT_DIR + "/",
        ]
        if not run_cmd(infer_cmd, f"[{i+1}/{total}] RL推理: {idx}"):
            continue

        if args.skip_gcode:
            success += 1
            continue

        # Step 2: 转 G-code（查找精调后的 npz 文件）
        # infer_rl.py 输出格式: {output}/{idx}_refined.npz
        refined_npz = os.path.join(OUTPUT_DIR, f"{idx}_refined.npz")
        if not os.path.exists(os.path.join(RL_DIR, refined_npz)):
            # 尝试其他可能的命名
            candidates = [
                os.path.join(OUTPUT_DIR, f"{idx}_refined.npz"),
                os.path.join(OUTPUT_DIR, f"0_refined.npz"),  # 可能只用 index 0
                os.path.join(OUTPUT_DIR, f"{idx}.npz"),
            ]
            found = None
            for c in candidates:
                if os.path.exists(os.path.join(RL_DIR, c)):
                    found = c
                    break
            if not found:
                print(f"  ⚠ 未找到精调输出，跳过 G-code")
                success += 1
                continue
            refined_npz = found

        gcode_out = os.path.join(OUTPUT_DIR, f"{idx}_refined.gcode")
        gcode_cmd = [
            sys.executable, "rl_to_gcode.py",
            "--input", refined_npz,
            "--output", gcode_out,
            "--alpha", args.alpha,
        ]
        if run_cmd(gcode_cmd, f"[{i+1}/{total}] G-code: {idx}"):
            success += 1

    print(f"\n{'='*60}")
    print(f"  完成! {success}/{total} 张处理成功")
    print(f"  输出目录: {os.path.join(RL_DIR, OUTPUT_DIR)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
