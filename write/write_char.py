"""
一键写汉字脚本：输入汉字 → 输出 GCode

用法:
    python write_char.py --char 福
    python write_char.py --char 永 --alpha 0.05
    python write_char.py --chars 刘镇颉 --alpha 0.04

依赖:
    calli_ext  conda 环境（LSTM 推理）
    calli_rl   conda 环境（RL 推理）
"""

import argparse
import os
import sys
import subprocess
import shutil
import time
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'rl_finetune', 'Callienv', 'envs'))


def run_cmd(cmd, conda_env=None, cwd=None):
    """运行命令，使用 conda 环境的 Python 解释器"""
    if cwd is None:
        cwd = PROJECT_ROOT
    if conda_env:
        base = os.path.expanduser('~/.conda/envs')
        for env_path in [f'{base}/{conda_env}', f'{base}/../envs/{conda_env}',
                         f'C:/Users/{os.environ.get("USERNAME","")}/.conda/envs/{conda_env}']:
            python_exe = os.path.normpath(os.path.join(env_path, 'python.exe'))
            if os.path.exists(python_exe):
                break
        # cmd starts with 'python ' — replace with full python path
        full = cmd.replace('python ', f'"{python_exe}" ', 1)
    else:
        full = cmd
    print(f"  [RUN] {full[:150]}...")
    result = subprocess.run(full, shell=True, cwd=cwd,
                            capture_output=True, text=True,
                            encoding='utf-8', errors='replace')
    if result.returncode != 0:
        stderr = result.stderr or ''
        lines = stderr.strip().split('\n')
        for line in lines[-3:]:
            print(f"  [ERR] {line[:120]}")
    return result


def render_char(char, out_dir):
    """Step 1: 渲染汉字为 PNG"""
    from PIL import Image, ImageDraw, ImageFont

    font_paths = [
        "C:/Windows/Fonts/simkai.ttf",
        "C:/Windows/Fonts/STKAITI.TTF",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ]
    font = None
    for p in font_paths:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, 200)
                break
            except Exception:
                continue

    # 用 temp_data 目录结构 (env 期望 folder_path/0.png + 0.npy)
    temp_dir = os.path.join(out_dir, 'temp_data')
    os.makedirs(temp_dir, exist_ok=True)

    img = Image.new('L', (256, 256), 255)
    draw = ImageDraw.Draw(img)
    bbox = font.getbbox(char)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (256 - w) // 2 - bbox[0]
    y = (256 - h) // 2 - bbox[1]
    draw.text((x, y), char, fill=0, font=font)

    png_path = os.path.join(temp_dir, '1.png')  # test.py 需要 1.png
    img.save(png_path)
    print(f"[1/6] 渲染: {png_path}")
    return png_path, temp_dir


def lstm_inference(png_dir, lstm_model='new_train_phase_2', conda_env='calli_ext'):
    """Step 2: Phase 1 LSTM 粗轨迹提取"""
    cmd = (f'python seq_extract/test.py '
           f'--input {png_dir} '
           f'--model {lstm_model}')
    result = run_cmd(cmd, conda_env=conda_env)
    # Check if npz was created
    npz_path = os.path.join(PROJECT_ROOT, 'tools', '1.npz')
    if os.path.exists(npz_path):
        d = np.load(npz_path, allow_pickle=True)
        draw = int(np.sum(d['strokes_data'][:, 0] == 0))
        lift = int(np.sum(d['strokes_data'][:, 0] == 1))
        print(f"[2/6] LSTM 粗轨迹: {d['strokes_data'].shape[0]} strokes "
              f"(draw:{draw}, lift:{lift})")
        return npz_path
    else:
        print("[2/6] LSTM 推理失败")
        return None


def convert_npz_to_npy(npz_path, out_dir):
    """Step 3: npz → npy，通过子进程在 calli_rl 环境中运行"""
    script = (
        "import sys; sys.path.insert(0, r'" + PROJECT_ROOT + "\\rl_finetune\\Callienv\\envs'); "
        "import numpy as np, skel_utils, os, shutil; "
        "d = np.load(r'" + npz_path + "', allow_pickle=True); "
        "gp = skel_utils.make_global_nplist("
        "d['strokes_data'], d['init_cursors'], "
        "int(d['image_size']), list(d['round_length']), "
        "cursor_type='next', min_window_size=32, raster_size=128); "
        "arr = np.array(gp); "
        "scale = 256 / int(d['image_size']); "
        "arr[:, 1:] *= scale; "
        "temp_dir = r'" + out_dir + "\\temp_data'; "
        "os.makedirs(temp_dir, exist_ok=True); "
        "npy_path = os.path.join(temp_dir, '0.npy'); "
        "np.save(npy_path, arr); "
        "png_src = os.path.join(temp_dir, '1.png'); "
        "png_dst = os.path.join(temp_dir, '0.png'); "
        "os.path.exists(png_src) and not os.path.exists(png_dst) and shutil.copy(png_src, png_dst); "
        "print('npy_path:' + npy_path)"
    )
    result = run_cmd(f'python -c "{script}"', conda_env='calli_rl')
    stdout = result.stdout or ''
    for line in stdout.split('\n'):
        if line.startswith('npy_path:'):
            npy_path = line.split(':', 1)[1].strip()
            d = np.load(npz_path, allow_pickle=True)
            print(f"[3/6] npz→npy: {d['strokes_data'].shape} → {npy_path}")
            return npy_path
    print("[3/6] npz→npy 失败")
    return None


def rl_inference(out_dir, model_path, conda_env='calli_rl'):
    """Step 4: RL SAC 精调推理"""
    temp_dir = os.path.join(out_dir, 'temp_data')
    cmd = (f'python rl_finetune/infer_rl.py '
           f'--model {model_path} '
           f'--image {temp_dir}/0.png '
           f'--skel {temp_dir}/0.npy '
           f'--tool brush '
           f'--tool-property rl_finetune/tool_property/brush.json '
           f'--output {out_dir}/')
    result = run_cmd(cmd, conda_env=conda_env)

    # infer_rl saves as {img_name}_refined.npz
    refined = None
    if os.path.exists(out_dir):
        for f in os.listdir(out_dir):
            if f.endswith('_refined.npz'):
                refined = os.path.join(out_dir, f)
                break

    if refined and os.path.exists(refined):
        d = np.load(refined, allow_pickle=True)
        print(f"[4/6] RL 精调完成: {d['trajectories'].shape}")
        return refined
    else:
        print("[4/6] RL 推理失败")
        return None


def generate_gcode(refined_path, out_dir, alpha=0.04, conda_env='calli_rl',
                   merge_threshold=15.0):
    """Step 5: 生成 GCode（带 Z 轴变化）"""
    gcode_path = os.path.join(out_dir, 'output.gcode')
    cmd = (f'python rl_finetune/rl_to_gcode.py '
           f'--input {refined_path} '
           f'--output {gcode_path} '
           f'--alpha {alpha} '
           f'--merge-threshold {merge_threshold} '
           f'--use-z-variation')
    result = run_cmd(cmd, conda_env=conda_env)

    if os.path.exists(gcode_path):
        with open(gcode_path) as f:
            lines = f.readlines()
        print(f"[5/6] GCode: {len(lines)} lines → {gcode_path}")
        return gcode_path
    else:
        print("[5/6] GCode 生成失败")
        return None


def main():
    parser = argparse.ArgumentParser(description="一键写汉字：输入汉字 → 输出 GCode")
    parser.add_argument('--char', '-c', type=str, default='福',
                        help='要写的单个汉字')
    parser.add_argument('--chars', type=str, default=None,
                        help='要写的多个汉字（每个都一样流程）')
    parser.add_argument('--alpha', type=float, default=0.04,
                        help='字符物理宽度(米), default=0.04')
    parser.add_argument('--model', '-m', type=str,
                        default='rl_finetune/result/models/demo/checkpoint_epoch3.pth',
                        help='RL 模型路径 (默认: 官方 30000 步模型)')
    parser.add_argument('--lstm-model', type=str, default='new_train_phase_2',
                        help='LSTM checkpoint 名 (outputs/snapshot/ 下)')
    parser.add_argument('--merge-threshold', type=float, default=15.0,
                        help='笔画合并距离阈值(mm), 默认 15.0, 增大合并更多笔画')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录（默认: rl_finetune/result/{字}/)')
    args = parser.parse_args()

    chars = list(args.chars) if args.chars else [args.char]
    start = time.time()

    for ch in chars:
        print(f"\n{'='*60}")
        print(f"  写: {ch}")
        print(f"{'='*60}")

        out_dir = args.output or os.path.join(PROJECT_ROOT, 'rl_finetune', 'result', 'char_out')
        if not args.output:
            import shutil
            if os.path.exists(out_dir):
                shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)

        # Step 1: 渲染
        png_path, temp_dir = render_char(ch, out_dir)

        # Step 2: LSTM 推理
        npz_path = lstm_inference(temp_dir, args.lstm_model)
        if npz_path is None:
            print(f"  [SKIP] {ch}: LSTM 推理失败")
            continue

        # Step 3: npz → npy
        npy_path = convert_npz_to_npy(npz_path, out_dir)

        # Step 4: RL 推理
        refined_path = rl_inference(out_dir, args.model)
        if refined_path is None:
            print(f"  [SKIP] {ch}: RL 推理失败")
            continue

        # Step 5: GCode
        gcode_path = generate_gcode(refined_path, out_dir, args.alpha,
                                    merge_threshold=args.merge_threshold)
        if gcode_path:
            # Step 6: 汇总
            d = np.load(refined_path, allow_pickle=True)
            traj = d['trajectories']
            draw = int(np.sum(traj[:, 0] == 0))
            print(f"[6/6] ✅ 完成! GCode: {gcode_path}")
            print(f"      笔画: {traj.shape[0]}, 画:{draw}, 抬:{traj.shape[0]-draw}")

    elapsed = time.time() - start
    print(f"\n总耗时: {elapsed:.1f}s")


if __name__ == '__main__':
    main()
