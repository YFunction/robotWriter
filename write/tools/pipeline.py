#!/usr/bin/env python3
"""
一键处理：图片 → Phase 2 → RL → G-code
用法: python pipeline.py drawInput/R-C.jpg --alpha 0.04
"""

import os, sys, argparse, subprocess, shutil
from PIL import Image

SEQ = r"d:\write\seq_extract"
RL  = r"d:\write\rl_finetune"
TOOLS = os.path.join(SEQ, "tools")
MODEL_PHASE2 = "new_train_phase_2"
MODEL_RL = "result/models/demo/checkpoint_epoch3.pth"
TOOL = "brush"
TOOL_PROP = "tool_property/brush.json"

def preprocess(src, out_dir):
    """转 256×256 灰度 PNG"""
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(src))[0]
    dst = os.path.join(out_dir, f"{name}.png")
    img = Image.open(src).convert('L').resize((256, 256), Image.LANCZOS)
    # 反转: 原图黑底白字 → 白底黑字
    img = Image.eval(img, lambda x: 255 - x) if _is_dark_bg(img) else img
    img.save(dst)
    return dst, name

def _is_dark_bg(img):
    """检测是否深色背景（边缘像素平均值 < 128）"""
    import numpy as np
    arr = np.array(img)
    edge = np.concatenate([arr[0,:], arr[-1,:], arr[:,0], arr[:,-1]])
    return edge.mean() < 128

def run_phase2(png_path, model=MODEL_PHASE2):
    """Phase 2 推理"""
    sys.path.insert(0, SEQ)
    os.chdir(SEQ)
    from test_vectorization import main
    name = os.path.basename(png_path).replace('.png', '')
    main(model, png_path, 1)
    npz = os.path.join(TOOLS, f"{name}.npz")
    return npz if os.path.exists(npz) else None

def run_rl(skel_npz, png_path, alpha):
    """RL 推理 + G-code"""
    name = os.path.basename(skel_npz).replace('.npz', '')
    out_dir = os.path.join(RL, "result", "char_out")
    os.makedirs(out_dir, exist_ok=True)

    # 准备 RL 输入
    sys.path.insert(0, os.path.join(RL, "Callienv", "envs"))
    import skel_utils
    import numpy as np

    data = np.load(skel_npz, allow_pickle=True)
    strokes = data['strokes_data']
    cursors = data['init_cursors']
    img_sz = int(data['image_size'])
    rounds = list(data['round_length'])

    pts = skel_utils.make_global_nplist(strokes, cursors, img_sz, rounds,
        cursor_type='next', min_window_size=32, raster_size=128)
    arr = np.array(pts)
    arr[:, 1:] *= 256 / img_sz
    # 修复 pen_state
    fixed, off = [], 0
    for rl in rounds:
        seg = arr[off:off+int(rl)].copy()
        if len(seg) > 0:
            seg[0, 0] = 1.0; seg[1:, 0] = 0.0
        fixed.append(seg); off += int(rl)
    arr = np.concatenate(fixed)

    tmp_dir = os.path.join(RL, "data", "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    np.save(os.path.join(tmp_dir, "0.npy"), arr)
    Image.open(png_path).convert('L').resize((256, 256)).save(os.path.join(tmp_dir, "0.png"))

    # RL 推理
    r = subprocess.run([sys.executable, "infer_rl.py",
        "--model", MODEL_RL, "--image", "data/tmp/0.png",
        "--skel", "data/tmp/0.npy", "--tool", TOOL,
        "--tool-property", TOOL_PROP,
        "--output", f"result/char_out/"],
        cwd=RL, capture_output=True, text=True, timeout=300)
    print(r.stdout[-500:] if r.stdout else r.stderr[-500:])

    refined = os.path.join(RL, "result", "char_out", "0_refined.npz")
    shutil.copy(refined, os.path.join(out_dir, f"{name}_refined.npz"))

    # G-code
    gcode = os.path.join(RL, "result", "char_out", f"{name}.gcode")
    subprocess.run([sys.executable, "rl_to_gcode.py",
        "--input", refined, "--output", gcode,
        "--alpha", str(alpha)], cwd=RL)
    return gcode

def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--alpha", type=float, default=0.04)
    p.add_argument("--phase2-only", action="store_true")
    args = p.parse_args()

    png, name = preprocess(args.image, os.path.join(RL, "data", "tmp"))
    print(f"1. 预处理: {png}")

    npz = run_phase2(png)
    if not npz: print("Phase 2 失败"); return
    print(f"2. Phase 2: {npz}")

    if args.phase2_only:
        print("完成 (仅 Phase 2)")
        return

    gcode = run_rl(npz, png, args.alpha)
    print(f"3. G-code: {gcode}")
    print(f"\n完成! 输出: {gcode}")

if __name__ == "__main__":
    main()
