"""
RL 精调轨迹 → GCode 转换器

用法:
    python rl_to_gcode.py --input ./result/inference/0_refined.npz --output ./result/inference/0_refined.gcode --alpha 0.04

机械臂工作范围约束:
    扇形区域：内半径 230mm，外半径 380mm，原点 (0,0)
    超出范围的点会自动钳制到最近的有效边界
"""

import numpy as np
import argparse
import os
import math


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


def clamp_to_annulus(x_mm, y_mm, r_min=230.0, r_max=380.0):
    """
    将坐标钳制到环形区域内（保持角度不变）
    
    Args:
        x_mm, y_mm: 目标坐标 (mm)，原点在 (0,0)
        r_min: 内半径 (mm)
        r_max: 外半径 (mm)
    
    Returns:
        (new_x, new_y, was_clamped, original_r)
    """
    r = math.sqrt(x_mm * x_mm + y_mm * y_mm)
    
    if r == 0:
        # 原点——推到内半径，默认方向 (1,0)
        return (r_min, 0.0, True, 0.0)
    
    if r_min <= r <= r_max:
        return (x_mm, y_mm, False, r)
    
    # 钳制到最近的边界，保持角度
    scale = (r_min if r < r_min else r_max) / r
    return (x_mm * scale, y_mm * scale, True, r)


def compute_z_variation(idx, stroke_len, draw_points):
    """笔画 Z 深度: 起笔轻(-0.5mm) → 行笔重(-5.0mm) → 收笔轻"""
    if stroke_len < 3:
        return -0.5
    t = idx / max(stroke_len - 1, 1)
    z_min, z_max = -0.5, -5.0  # mm
    z = z_min + (z_max - z_min) * math.sin(t * math.pi)
    return z


def main():
    parser = argparse.ArgumentParser(description="RL 精调轨迹 → GCode")
    parser.add_argument('--input', '-i', required=True, help='输入 .npz (RL 推理输出)')
    parser.add_argument('--output', '-o', default=None, help='输出 .gcode')
    parser.add_argument('--alpha', type=float, default=0.04, help='字符物理宽度(米)')
    parser.add_argument('--z-safe', type=float, default=0.03, help='安全高度(米)')
    parser.add_argument('--z-draw', type=float, default=-3.0, help='书写深度(mm), 负值=更深, 默认-3.0')
    parser.add_argument('--feedrate-draw', type=int, default=2000, help='书写速度 mm/min')
    parser.add_argument('--feedrate-travel', type=int, default=5000, help='空移速度 mm/min')
    parser.add_argument('--use-z-variation', action='store_true',
                        help='启用笔画内 Z 轴变化（起笔轻→行笔重→收笔轻）')
    parser.add_argument('--offset-x', type=float, default=0.0, help='X 偏移(mm)')
    parser.add_argument('--offset-y', type=float, default=0.0, help='Y 偏移(mm), HOME原点=0')
    # 工作范围约束
    parser.add_argument('--inner-radius', type=float, default=230.0,
                        help='机械臂内半径(mm), 默认 230')
    parser.add_argument('--outer-radius', type=float, default=350.0,
                        help='机械臂外半径(mm), 默认 350（实测上限约350）')
    parser.add_argument('--auto-fit', action='store_true',
                        help='自动缩放+平移以适配工作范围')
    parser.add_argument('--merge-threshold', type=float, default=15.0,
                        help='笔画合并距离阈值(mm), 相邻笔画间距小于此值则合并, 默认 15.0')
    parser.add_argument('--no-rotate', action='store_true',
                        help='跳过顺时针 90° 旋转 (默认开启旋转)')
    args = parser.parse_args()

    # 加载 RL 精调轨迹
    data = np.load(args.input, allow_pickle=True)
    traj = data['trajectories']  # (N, 3): [pen_state, x, y]

    # 坐标缩放: 归一化 [0,1] → 毫米
    scale = args.alpha * 3000  # 毫米/单位

    z_safe_mm = args.z_safe * 1000

    # 收集所有坐标点（缩放 + 偏移，暂不旋转）
    all_x_mm, all_y_mm = [], []
    for row in traj:
        x = float(row[1])
        y = float(row[2])
        x_mm = x * scale + args.offset_x
        y_mm = y * scale + args.offset_y
        all_x_mm.append(x_mm)
        all_y_mm.append(y_mm)

    r_min, r_max = args.inner_radius, args.outer_radius
    if args.auto_fit:
        xs = [x for x in all_x_mm]
        ys = [y for y in all_y_mm]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        cx_fit = (x_min + x_max) / 2
        cy_fit = (y_min + y_max) / 2
        
        # 目标：轨迹中心移到 (0,0)（HOME G92 原点），约束在 ±90mm
        limit = 90.0
        current_half = max(x_max - cx_fit, cx_fit - x_min, y_max - cy_fit, cy_fit - y_min, 1)
        fit_scale = min(1.0, limit / current_half)
        
        new_all_x, new_all_y = [], []
        for x, y in zip(all_x_mm, all_y_mm):
            nx = (x - cx_fit) * fit_scale
            ny = (y - cy_fit) * fit_scale
            new_all_x.append(nx)
            new_all_y.append(ny)
        
        all_x_mm, all_y_mm = new_all_x, new_all_y
        print(f"[AutoFit] 中心 ({cx_fit:.0f},{cy_fit:.0f}) → (0,0), "
              f"缩放 {fit_scale:.3f}x, 工作区 ±{limit}mm")

    # ── 绕几何中心顺时针旋转 90 度 ──
    rot_cx, rot_cy, rot_side = 0.0, 0.0, 0.0
    if not args.no_rotate:
        rot_cx, rot_cy, rot_side = compute_rotation_center(all_x_mm, all_y_mm)
        for i in range(len(all_x_mm)):
            all_x_mm[i], all_y_mm[i] = rotate_90_cw_around_center(
                all_x_mm[i], all_y_mm[i], rot_cx, rot_cy
            )

    # ── 构建笔画列表 ────────────────────────────
    lines = []
    lines.append("; GCode from RL refined trajectory")
    lines.append(f"; Source: {args.input}, alpha={args.alpha}m")
    if not args.no_rotate:
        lines.append(f"; Rotated 90deg CW around ({rot_cx:.1f},{rot_cy:.1f}) square={rot_side:.1f}mm")
    lines.append(f"; Work area: r=[{r_min}, {r_max}]mm, origin=(0,0)")
    lines.append("G21 ; mm")
    lines.append("G90 ; absolute positioning")
    lines.append(f"G0 Z{z_safe_mm:.2f} F{args.feedrate_travel}")
    lines.append("")

    # 构建笔画列表
    strokes = []
    current_stroke = []
    for i, row in enumerate(traj):
        pen = int(row[0])
        if pen == 0:
            current_stroke.append((all_x_mm[i], all_y_mm[i]))
        else:
            if current_stroke:
                strokes.append(current_stroke)
                current_stroke = []
    if current_stroke:
        strokes.append(current_stroke)

    # ── 合并相邻笔画（间距 < merge_threshold 自动连接）───────
    merge_threshold = args.merge_threshold  # mm
    merged_strokes = []
    if strokes:
        current = strokes[0][:]
        for next_s in strokes[1:]:
            ex, ey = current[-1]
            sx, sy = next_s[0]
            dist = math.sqrt((ex - sx)**2 + (ey - sy)**2)
            if dist < merge_threshold:
                current.extend(next_s)  # 连接
            else:
                merged_strokes.append(current)
                current = next_s[:]
        merged_strokes.append(current)
    
    if len(strokes) != len(merged_strokes):
        print(f"[Merge] 笔画合并: {len(strokes)} → {len(merged_strokes)} (阈值 {merge_threshold:.1f}mm)")
    strokes = merged_strokes

    # G90 绝对模式逐笔画
    for stroke in strokes:
        if not stroke:
            continue
        
        # 抬笔到安全高度 → 飞到笔画起点
        lines.append(f"G0 Z{z_safe_mm:.2f} ; lift")
        lines.append(f"G0 X{stroke[0][0]:.2f} Y{stroke[0][1]:.2f} ; ->start")
        
        # 下笔到起始深度
        z_first = compute_z_variation(0, len(stroke), stroke) if args.use_z_variation else args.z_draw
        lines.append(f"G1 Z{z_first:.2f} F{args.feedrate_draw} ; down")
        
        # 逐点画线（绝对坐标）
        for i, (px, py) in enumerate(stroke):
            if args.use_z_variation:
                z = compute_z_variation(i, len(stroke), stroke)
            else:
                z = args.z_draw
            
            prev_z = compute_z_variation(i-1, len(stroke), stroke) if (args.use_z_variation and i > 0) else z_first
            if abs(z - prev_z) > 0.05:
                lines.append(f"G1 X{px:.2f} Y{py:.2f} Z{z:.2f}")
            else:
                lines.append(f"G1 X{px:.2f} Y{py:.2f}")

    # 结束
    lines.append(f"G0 Z{z_safe_mm:.2f} ; lift")
    lines.append("M2 ; end")

    # 输出
    output_path = args.output or args.input.replace('.npz', '.gcode')
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    total_draw = sum(len(s) for s in strokes)
    total_lift = len(traj) - total_draw
    print(f"GCode saved: {output_path}")
    print(f"  Points: {len(traj)}, Draw: {total_draw}, Lift: {total_lift}")
    print(f"  Strokes: {len(strokes)}, Lines: {len(lines)}")


if __name__ == '__main__':
    main()
