"""Phase 2 → G-code (无 RL)"""
import numpy as np, sys, os


def rotate_90_cw_around_center(x, y, cx, cy):
    """绕几何中心 (cx, cy) 顺时针旋转 90 度: (x, y) → (cx + (y-cy), cy - (x-cx))"""
    return cx + (y - cy), cy - (x - cx)


def compute_rotation_center(xs, ys):
    """
    计算旋转中心：以坐标最小点为基准，以 max(w,h) 为边长的正方形中心。
    返回 (cx, cy, side)
    """
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w, h = max_x - min_x, max_y - min_y
    side = max(w, h, 1.0)
    cx = min_x + side / 2.0
    cy = min_y + side / 2.0
    return cx, cy, side


name = sys.argv[1] if len(sys.argv) > 1 else "R-C"
alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.04
max_size = float(sys.argv[3]) if len(sys.argv) > 3 else 100   # mm
offset_x = float(sys.argv[4]) if len(sys.argv) > 4 else 0      # mm
offset_y = float(sys.argv[5]) if len(sys.argv) > 5 else 240    # mm
no_rotate = sys.argv[6] if len(sys.argv) > 6 else ""           # 任意非空字符串跳过旋转

arr = np.load(f"../seq_extract/tools/{name}.npz", allow_pickle=True)
strokes = arr["strokes_data"]
cursors = arr["init_cursors"]
img_sz = int(arr["image_size"])
rounds = list(arr["round_length"])

sys.path.insert(0, "Callienv/envs")
import skel_utils

pts = skel_utils.make_global_nplist(
    strokes, cursors, img_sz, rounds,
    cursor_type="next", min_window_size=32, raster_size=128
)
arr = np.array(pts)
arr[:, 1:] *= 256 / img_sz

fixed, off = [], 0
for rl in rounds:
    seg = arr[off : off + int(rl)].copy()
    if len(seg) > 0:
        seg[0, 0] = 1.0
        seg[1:, 0] = 0.0
    fixed.append(seg)
    off += int(rl)
arr = np.concatenate(fixed)

# 缩放到 max_size mm 范围内，保持比例
bbox_w = arr[:, 1:].max() - arr[:, 1:].min()
scale = max_size / max(bbox_w, 1)

lines = ["G21", "G90", "G0 Z10"]

# —— 第一遍：收集所有缩放+偏移后的点，计算包围盒与旋转中心 ——
if not no_rotate:
    all_xs, all_ys = [], []
    for row in arr:
        x0 = row[1] * scale + offset_x; y0 = row[2] * scale + offset_y
        x2 = row[5] * scale + offset_x; y2 = row[6] * scale + offset_y
        all_xs.extend([x0, x2])
        all_ys.extend([y0, y2])
    cx, cy, side = compute_rotation_center(all_xs, all_ys)
    lines.append(f"; Rotated 90deg CW around ({cx:.1f},{cy:.1f}) square={side:.1f}mm")

# —— 第二遍：生成 G-code ——
for row in arr:
    pen = int(row[0])
    # 缩放 + 偏移
    x0, y0 = row[1] * scale + offset_x, row[2] * scale + offset_y
    x1, y1 = row[3] * scale + offset_x, row[4] * scale + offset_y
    x2, y2 = row[5] * scale + offset_x, row[6] * scale + offset_y
    # 绕几何中心顺时针旋转 90 度
    if not no_rotate:
        x0, y0 = rotate_90_cw_around_center(x0, y0, cx, cy)
        x1, y1 = rotate_90_cw_around_center(x1, y1, cx, cy)
        x2, y2 = rotate_90_cw_around_center(x2, y2, cx, cy)
    if pen == 1:
        lines.append("G0 Z10")
        lines.append(f"G0 X{x0:.3f} Y{y0:.3f}")
        lines.append("G0 Z2")
    lines.append(f"G1 X{x2:.3f} Y{y2:.3f} F800")
lines += ["G0 Z10", "M2"]

out_dir = "result/char_out"
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, f"{name}_phase2.gcode")
rot_tag = " rot=90CW" if not no_rotate else ""
with open(out, "w") as f:
    f.write(f"; Phase2 only (no RL) size={max_size}mm offset=({offset_x},{offset_y}){rot_tag}\n")
    f.write("\n".join(lines))

draws = sum(1 for l in lines if l.startswith("G1"))
lifts = sum(1 for l in lines if l == "G0 Z10")
print(f"Saved: {out}  ({draws} draw, {lifts} lift, size={bbox_w*scale:.1f}mm, offset=({offset_x},{offset_y}))")
