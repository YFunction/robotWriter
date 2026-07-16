"""
一键推理脚本：输入图片 → 输出 GCode

用法:
    python run_pipeline.py --image 人.jpg
    python run_pipeline.py --image calligraphy.png --alpha 0.05 --tool brush
    python run_pipeline.py --image photo.jpg --output ./my_result/

流水线:
    [1/5] 图片预处理 (any → square PNG)
    [2/5] LSTM 粗轨迹提取 (calli_ext 环境)
    [3/5] npz → npy 坐标转换 (calli_rl 环境)
    [4/5] RL SAC 笔触精调 (calli_rl 环境)
    [5/5] 生成 GCode
"""

import argparse
import os
import sys
import subprocess
import shutil
import time
import numpy as np
from PIL import Image

# ── 项目根目录 ─────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'rl_finetune', 'Callienv', 'envs'))


# ═══════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════

def find_conda_python(env_name):
    """查找 conda 环境中 Python 解释器的路径"""
    candidates = [
        os.path.expanduser(f'~/.conda/envs/{env_name}/python.exe'),
        os.path.expanduser(f'~/.conda/envs/{env_name}/bin/python'),
        f'C:/Users/{os.environ.get("USERNAME","")}/.conda/envs/{env_name}/python.exe',
        f'D:/ProgramData/anaconda3/envs/{env_name}/python.exe',
    ]
    for p in candidates:
        p = os.path.normpath(p)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"找不到 conda 环境 '{env_name}' 的 Python，请检查路径。")


def run_cmd(cmd, conda_env=None, cwd=None):
    """在指定 conda 环境中运行命令，返回 CompletedProcess"""
    if cwd is None:
        cwd = PROJECT_ROOT
    if conda_env:
        python_exe = find_conda_python(conda_env)
        # 将开头的 "python " 替换为完整路径
        if cmd.startswith('python '):
            full = f'"{python_exe}" {cmd[len("python "):]}'
        else:
            full = f'"{python_exe}" {cmd}'
    else:
        full = cmd

    print(f"  [RUN] {full[:180]}{'...' if len(full) > 180 else ''}")
    result = subprocess.run(
        full, shell=True, cwd=cwd,
        capture_output=True, text=True,
        encoding='utf-8', errors='replace'
    )
    if result.returncode != 0:
        stderr = (result.stderr or '').strip()
        if stderr:
            for line in stderr.split('\n')[-5:]:
                print(f"  [ERR] {line[:150]}")
    return result


# ═══════════════════════════════════════════════════════════
# 流水线步骤
# ═══════════════════════════════════════════════════════════

def step1_preprocess(image_path, work_dir):
    """[1/5] 预处理：任意图片 → 正方形 PNG (256×256)"""
    os.makedirs(work_dir, exist_ok=True)

    img = Image.open(image_path).convert('RGB')
    w, h = img.size
    size = max(w, h)

    # 正方形白底画布
    canvas = Image.new('RGB', (size, size), (255, 255, 255))
    canvas.paste(img, ((size - w) // 2, (size - h) // 2))

    # 缩放到 256
    canvas = canvas.resize((256, 256), Image.LANCZOS)

    png_path = os.path.join(work_dir, 'input.png')
    canvas.save(png_path, 'PNG')
    print("[1/5] 预处理: {} ({}x{}) -> {} (256x256)".format(image_path, w, h, png_path))
    return png_path


def step2_lstm_inference(png_dir, lstm_model='new_train_phase_2',
                          conda_env='calli_ext'):
    """[2/5] LSTM 粗轨迹提取

    注意：seq_extract/test.py 内部使用相对路径
    (../outputs/snapshot, ./tools/)，所以必须在 seq_extract/ 目录下运行。
    png_dir 需要是相对于 seq_extract/ 的路径，或绝对路径。
    """
    seq_dir = os.path.join(PROJECT_ROOT, 'seq_extract')

    # 构建相对于 seq_extract/ 的输入目录路径
    if os.path.isabs(png_dir):
        rel_input = png_dir
    else:
        rel_input = os.path.relpath(png_dir, seq_dir)

    cmd = (f'python test.py '
           f'--input {rel_input} '
           f'--model {lstm_model}')
    run_cmd(cmd, conda_env=conda_env, cwd=seq_dir)

    # 查找输出 npz：文件名来自输入图片名
    npz_dir = os.path.join(PROJECT_ROOT, 'seq_extract', 'tools')
    npz_path = os.path.join(npz_dir, 'input.npz')

    if os.path.exists(npz_path):
        d = np.load(npz_path, allow_pickle=True)
        draw = int(np.sum(d['strokes_data'][:, 0] == 0))
        lift = int(np.sum(d['strokes_data'][:, 0] == 1))
        print("[2/5] LSTM 粗轨迹: {} points (draw:{}, lift:{}) -> {}".format(
              d['strokes_data'].shape[0], draw, lift, npz_path))
        return npz_path
    else:
        # 尝试找最新的 npz
        npz_files = sorted(
            [f for f in os.listdir(npz_dir) if f.endswith('.npz')],
            key=lambda x: os.path.getmtime(os.path.join(npz_dir, x)),
            reverse=True
        )
        if npz_files:
            npz_path = os.path.join(npz_dir, npz_files[0])
            print("[2/5] LSTM 粗轨迹 -> {}".format(npz_path))
            return npz_path
        print("[2/5] [FAIL] LSTM 推理失败：未找到输出 npz")
        return None


def step3_npz_to_npy(npz_path, work_dir, conda_env='calli_rl'):
    """[3/5] npz → npy 坐标转换 + 准备 RL 输入"""
    temp_dir = os.path.join(work_dir, 'temp_data')
    os.makedirs(temp_dir, exist_ok=True)

    # 复制图片作为 RL 输入
    png_src = os.path.join(work_dir, 'input.png')
    png_dst = os.path.join(temp_dir, '0.png')
    shutil.copy(png_src, png_dst)

    # 在 calli_rl 环境中运行坐标转换
    script = (
        "import sys; sys.path.insert(0, r'" + PROJECT_ROOT + r"\rl_finetune\Callienv\envs'); "
        "import numpy as np, skel_utils; "
        "d = np.load(r'" + npz_path.replace('\\', '/') + "', allow_pickle=True); "
        "gp = skel_utils.make_global_nplist("
        "d['strokes_data'], d['init_cursors'], "
        "int(d['image_size']), list(d['round_length']), "
        "cursor_type='next', min_window_size=32, raster_size=128); "
        "arr = np.array(gp); "
        "scale = 256 / int(d['image_size']); "
        "arr[:, 1:] *= scale; "
        "npy_path = r'" + temp_dir.replace('\\', '/') + "/0.npy'; "
        "np.save(npy_path, arr); "
        "print('SAVED:' + npy_path)"
    )
    result = run_cmd(f'python -c "{script}"', conda_env=conda_env, cwd=PROJECT_ROOT)

    npy_path = os.path.join(temp_dir, '0.npy')
    if os.path.exists(npy_path):
        arr = np.load(npy_path)
        print("[3/5] npz->npy: {} -> {}".format(arr.shape, npy_path))
        return npy_path
    else:
        print("[3/5] [FAIL] npz→npy 失败")
        return None


def step4_rl_inference(work_dir, model_path, tool='brush',
                        conda_env='calli_rl'):
    """[4/5] RL SAC 笔触精调"""
    temp_dir = os.path.join(work_dir, 'temp_data')
    tool_prop = os.path.join(PROJECT_ROOT, 'rl_finetune', 'tool_property',
                             f'{tool}.json')

    cmd = (f'python rl_finetune/infer_rl.py '
           f'--model {model_path} '
           f'--image {temp_dir}/0.png '
           f'--skel {temp_dir}/0.npy '
           f'--tool {tool} '
           f'--tool-property {tool_prop} '
           f'--output {work_dir}/')
    run_cmd(cmd, conda_env=conda_env, cwd=PROJECT_ROOT)

    # 查找精调输出
    refined = None
    if os.path.exists(work_dir):
        for f in os.listdir(work_dir):
            if f.endswith('_refined.npz'):
                refined = os.path.join(work_dir, f)
                break

    if refined and os.path.exists(refined):
        d = np.load(refined, allow_pickle=True)
        print("[4/5] RL 精调完成: {} -> {}".format(d['trajectories'].shape, refined))
        return refined
    else:
        print("[4/5] [FAIL] RL 推理失败")
        return None


def step5_generate_gcode(refined_path, output_path, alpha=0.04,
                          conda_env='calli_rl', use_z_variation=True,
                          merge_threshold=15.0):
    """[5/5] 生成 GCode"""
    z_flag = '--use-z-variation' if use_z_variation else ''
    cmd = (f'python rl_finetune/rl_to_gcode.py '
           f'--input {refined_path} '
           f'--output {output_path} '
           f'--alpha {alpha} '
           f'--merge-threshold {merge_threshold} '
           f'{z_flag}')
    run_cmd(cmd, conda_env=conda_env, cwd=PROJECT_ROOT)

    if os.path.exists(output_path):
        with open(output_path) as f:
            lines = f.readlines()
        d = np.load(refined_path, allow_pickle=True)
        traj = d['trajectories']
        draw = int(np.sum(traj[:, 0] == 0))
        print("[5/5] [OK] GCode 生成: {} lines -> {}".format(len(lines), output_path))
        print(f"      轨迹点: {traj.shape[0]}, 画:{draw}, 抬:{traj.shape[0]-draw}")
        return output_path
    else:
        print("[5/5] [FAIL] GCode 生成失败")
        return None


# ═══════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='CalliRewrite 一键推理：图片 → GCode',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python run_pipeline.py --image 人.jpg
    python run_pipeline.py --image calligraphy.png --alpha 0.05
    python run_pipeline.py --image photo.jpg --tool fude_pen --output ./results/
        """
    )
    parser.add_argument('--image', '-i', required=True,
                        help='输入图片路径（支持 jpg/png/bmp 等常见格式）')
    parser.add_argument('--output', '-o', default=None,
                        help='输出目录（默认: outputs/<图片名>/）')
    parser.add_argument('--alpha', type=float, default=0.04,
                        help='字符物理宽度(米), default=0.04')
    parser.add_argument('--tool', type=str, default='brush',
                        choices=['brush', 'fude_pen', 'flat_tip_marker'],
                        help='书写工具类型, default=brush')
    parser.add_argument('--rl-model', type=str,
                        default='rl_finetune/result/models/demo/checkpoint_epoch3.pth',
                        help='RL 模型路径 (默认: 官方 30000 步模型)')
    parser.add_argument('--lstm-model', type=str, default='new_train_phase_2',
                        help='LSTM checkpoint 名称')
    parser.add_argument('--no-z-variation', action='store_true',
                        help='禁用 Z 轴深度变化')
    parser.add_argument('--merge-threshold', type=float, default=15.0,
                        help='笔画合并距离阈值(mm), 默认 15.0, 增大合并更多笔画')
    parser.add_argument('--keep-temp', action='store_true',
                        help='保留中间文件（默认清理）')
    args = parser.parse_args()

    # 验证输入
    if not os.path.exists(args.image):
        print("[FAIL] 文件不存在: {}".format(args.image))
        sys.exit(1)

    # 输出目录
    img_name = os.path.splitext(os.path.basename(args.image))[0]
    if args.output:
        work_dir = os.path.abspath(args.output)
    else:
        work_dir = os.path.join(PROJECT_ROOT, 'outputs', img_name)
    os.makedirs(work_dir, exist_ok=True)

    gcode_path = os.path.join(work_dir, f'{img_name}.gcode')

    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"  CalliRewrite 推理流水线")
    print(f"  输入: {args.image}")
    print(f"  输出: {gcode_path}")
    print(f"  工具: {args.tool}, alpha: {args.alpha}")
    print(f"{'='*60}\n")

    # ── Step 1: 预处理 ──
    png_path = step1_preprocess(args.image, work_dir)

    # ── Step 2: LSTM ──
    npz_path = step2_lstm_inference(work_dir, args.lstm_model)
    if npz_path is None:
        print("\n[FAIL] 流水线中止于 Step 2 (LSTM)")
        sys.exit(1)

    # ── Step 3: 坐标转换 ──
    npy_path = step3_npz_to_npy(npz_path, work_dir)
    if npy_path is None:
        print("\n[FAIL] 流水线中止于 Step 3 (坐标转换)")
        sys.exit(1)

    # ── Step 4: RL 精调 ──
    rl_model = args.rl_model
    if not os.path.isabs(rl_model):
        rl_model = os.path.join(PROJECT_ROOT, rl_model)
    refined_path = step4_rl_inference(work_dir, rl_model, args.tool)
    if refined_path is None:
        print("\n[FAIL] 流水线中止于 Step 4 (RL)")
        sys.exit(1)

    # ── Step 5: GCode ──
    final = step5_generate_gcode(
        refined_path, gcode_path, args.alpha,
        use_z_variation=not args.no_z_variation,
        merge_threshold=args.merge_threshold
    )

    # ── 清理临时文件 ──
    if not args.keep_temp:
        temp_dir = os.path.join(work_dir, 'temp_data')
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        # 删掉中间 npz（保留 refined.npz 和 gcode）
        for f in os.listdir(work_dir):
            if f in ('input.png',):
                os.remove(os.path.join(work_dir, f))

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    if final:
        print("  [OK] 完成!  耗时: {:.1f}s".format(elapsed))
        print(f"  GCode: {final}")
    else:
        print("  [FAIL] 失败!  耗时: {:.1f}s".format(elapsed))
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
