"""逐笔 RL 精调 + G-code（保持笔画分离）"""
import numpy as np, os, sys, subprocess, shutil
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "Callienv", "envs"))
import skel_utils

NAME = sys.argv[1] if len(sys.argv) > 1 else "1"
SIZE  = float(sys.argv[2]) if len(sys.argv) > 2 else 100
OFF_X = float(sys.argv[3]) if len(sys.argv) > 3 else 0
OFF_Y = float(sys.argv[4]) if len(sys.argv) > 4 else 240

MODEL = "result/models/demo/checkpoint_epoch3.pth"
OUT = os.path.join(BASE, "result", "char_out")

# 1. 加载 Phase 2 输出
npz = np.load(f"../seq_extract/tools/{NAME}.npz", allow_pickle=True)
s = npz["strokes_data"]
c = npz["init_cursors"]
sz = int(npz["image_size"])
rounds = list(npz["round_length"])

pts = skel_utils.make_global_nplist(
    s, c, sz, rounds, cursor_type="next", min_window_size=32, raster_size=128
)
arr = np.array(pts)
arr[:, 1:] *= 256 / sz

# 2. 按 pen_state=1 切分笔画
strokes_list = []
current = []
for row in arr:
    if row[0] > 0.5 and len(current) > 0:
        strokes_list.append(np.array(current))
        current = []
    current.append(row)
if len(current) > 0:
    strokes_list.append(np.array(current))

print(f"分割为 {len(strokes_list)} 笔")

# 3. 逐笔 RL 精调
os.makedirs(os.path.join(BASE, "data", "tmp"), exist_ok=True)
os.makedirs(OUT, exist_ok=True)

all_refined = []
for si, stroke in enumerate(strokes_list):
    if len(stroke) < 2:
        all_refined.append(stroke)
        continue

    # 准备单笔数据
    stroke[0, 0] = 1.0
    stroke[1:, 0] = 0.0
    np.save(os.path.join(BASE, "data", "tmp", "0.npy"), stroke)

    # 创建笔画遮罩图
    img = Image.new("L", (256, 256), 255)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    for row in stroke:
        draw.line([(row[1], row[2]), (row[5], row[6])], fill=0, width=3)
    img.save(os.path.join(BASE, "data", "tmp", "0.png"))

    # RL 推理
    r = subprocess.run([
        sys.executable, "infer_rl.py",
        "--model", MODEL,
        "--image", "data/tmp/0.png",
        "--skel", "data/tmp/0.npy",
        "--tool", "brush",
        "--tool-property", "tool_property/brush.json",
        "--output", "result/char_out/",
    ], cwd=BASE, capture_output=True, text=True, timeout=120)

    refined_path = os.path.join(OUT, "0_refined.npz")
    if os.path.exists(refined_path):
        refined = np.load(refined_path, allow_pickle=True)
        if "strokes" in refined:
            all_refined.append(refined["strokes"])
        else:
            all_refined.append(stroke)
        print(f"  笔 {si+1}: {len(stroke)} → {len(all_refined[-1])} pts")
    else:
        all_refined.append(stroke)
        print(f"  笔 {si+1}: {len(stroke)} pts (RL失败, 保留原始)")

# 4. 合并输出 G-code
bbox_w = max(s.max() - s.min() for s in strokes_list if len(s) > 1)
scale = SIZE / max(bbox_w, 1)

lines = ["G21", "G90", "G0 Z10"]
for stroke in all_refined:
    # 抬笔移到第一点
    x0 = stroke[0, 1] * scale + OFF_X
    y0 = stroke[0, 2] * scale + OFF_Y
    lines.append("G0 Z10")
    lines.append(f"G0 X{x0:.3f} Y{y0:.3f}")
    lines.append("G0 Z2")
    # 绘制整笔
    for pt in stroke:
        x, y = pt[5] * scale + OFF_X, pt[6] * scale + OFF_Y
        lines.append(f"G1 X{x:.3f} Y{y:.3f} F800")
lines += ["G0 Z10", "M2"]

gcode_path = os.path.join(OUT, f"{NAME}_stroke_refined.gcode")
with open(gcode_path, "w") as f:
    f.write(f"; Stroke-by-stroke RL refined size={SIZE}mm offset=({OFF_X},{OFF_Y})\n")
    f.write("\n".join(lines))

lifts = sum(1 for l in lines if l == "G0 Z10")
print(f"\nSaved: {gcode_path}")
print(f"  {len(strokes_list)} strokes, {sum(1 for l in lines if 'G1' in l)} draw, {lifts} lift")
