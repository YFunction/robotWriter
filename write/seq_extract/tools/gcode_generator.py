"""
GCode Generator for CalliRewrite
将 seq_extract 输出的 .npz 笔画数据转换为 Dobot Magician 机械臂 GCode

用法:
    python gcode_generator.py --input ../tools/banana_tree.npz --output banana_tree.gcode --alpha 0.04 --beta 0.5

数据流:
    .npz (strokes_data + init_cursors + round_length)
    → 全局坐标 (make_global_skel)
    → 物理坐标 (x * alpha, y * alpha)
    → r-z 标定映射
    → GCode 输出
"""

import numpy as np
import argparse
import os
import math


def make_global_skel(strokes_data, init_cursors, image_size, round_length,
                     min_window_size=32, raster_size=128):
    """
    将笔画数据从局部窗口坐标转换为全局图像坐标。
    仿照 skel_utils.make_global_nplist() 的核心逻辑。

    参数:
        strokes_data: (N, 7) — [pen_state, x1, y1, x2, y2, r2, s2]
        init_cursors:  (M, 2) — 每轮起始光标 [0,1)
        image_size:    int  — 画布尺寸
        round_length:  list[int] — 每轮笔画数

    返回:
        global_points: list of [pen_state, x, y, r] — 全局坐标，范围 [0, image_size]
    """
    global_points = []
    cursor_idx = 0

    prev_scaling = 1.0
    prev_window_size = float(raster_size)
    prev_x2y2 = None  # 上一笔终点

    for round_idx in range(len(round_length)):
        rl = round_length[round_idx]
        if cursor_idx >= len(init_cursors):
            break
        cursor_pos = init_cursors[cursor_idx]  # (2), [0,1)
        cursor_idx += 1

        for inner_i in range(rl):
            stroke_idx = int(np.sum(round_length[:round_idx])) + inner_i
            if stroke_idx >= len(strokes_data):
                break

            pen_state = strokes_data[stroke_idx, 0]
            stroke_params = strokes_data[stroke_idx, 1:]

            # 当前窗口大小
            curr_win_raw = prev_scaling * prev_window_size
            curr_win_raw = max(curr_win_raw, min_window_size)
            curr_win_raw = min(curr_win_raw, image_size)

            # 解析参数
            x1y1 = stroke_params[0:2].copy()  # 控制点 (tanh, [-1,1])
            x2y2 = stroke_params[2:4].copy()  # 终点 (tanh, [-1,1])
            r2 = stroke_params[4]              # 终点半径 (sigmoid)
            next_scaling = stroke_params[5]    # 下一缩放

            # x0y0 = 上一笔终点，第一笔从窗口中心开始
            if prev_x2y2 is None:
                x0y0 = np.array([0.0, 0.0])  # 窗口中心
            else:
                x0y0 = prev_x2y2.copy()

            # tanh→[0,1] 转换
            x0y0_norm = (x0y0 + 1.0) / 2.0
            x2y2_norm = (x2y2 + 1.0) / 2.0
            # 控制点：保持相对位置
            x1y1_norm = x0y0_norm + (x2y2_norm - x0y0_norm) * (x1y1 + 1.0) / 2.0

            # 窗口在大图中的位置
            cursor_in_large = cursor_pos * float(image_size)
            x1y1_a = cursor_in_large - curr_win_raw / 2.0
            x2y2_a = cursor_in_large + curr_win_raw / 2.0
            x1y1_a_floor = np.floor(x1y1_a)
            x2y2_a_ceil = np.ceil(x2y2_a)

            # 窗口内归一化坐标 → 大图全局坐标
            raster_size_b = x2y2_a_ceil - x1y1_a_floor
            x0y0_global = x0y0_norm * raster_size_b + np.array([x1y1_a_floor[1], x1y1_a_floor[0]])
            x1y1_global = x1y1_norm * raster_size_b + np.array([x1y1_a_floor[1], x1y1_a_floor[0]])
            x2y2_global = x2y2_norm * raster_size_b + np.array([x1y1_a_floor[1], x1y1_a_floor[0]])

            # 记录 (pen_state, start_x, start_y, ctrl_x, ctrl_y, end_x, end_y, r)
            global_points.append({
                'pen_state': int(pen_state),
                'x0': x0y0_global[0], 'y0': x0y0_global[1],
                'x1': x1y1_global[0], 'y1': x1y1_global[1],
                'x2': x2y2_global[0], 'y2': x2y2_global[1],
                'r': float(r2),
            })

            # 更新状态
            prev_x2y2 = x2y2.copy()
            prev_scaling = next_scaling
            prev_window_size = curr_win_raw

            # 更新光标
            new_offset = (x2y2_norm - np.array([0.5, 0.5])) * curr_win_raw
            new_cursor_large = cursor_in_large + np.array([new_offset[1], new_offset[0]])
            new_cursor_large = np.clip(new_cursor_large, 0, image_size - 1)
            cursor_pos = new_cursor_large / float(image_size)

    return global_points


def discretize_bezier(p0, p1, p2, num_points=20):
    """将二次贝塞尔曲线离散化为点序列"""
    t = np.linspace(0, 1, num_points)
    t = t.reshape(-1, 1)
    points = (1 - t)**2 * p0 + 2 * t * (1 - t) * p1 + t**2 * p2
    return points


def default_rz_func(r_meters):
    """
    默认 r-z 标定函数 (示例: 毛笔)
    r: 笔宽 (米)
    返回: z 高度 (米)，越负压越重
    """
    # 示例：线性映射，r越大压得越重(越负)
    r_min_m = 0.00025
    r_max_m = 0.005
    z_touch = 0.0      # 刚好接触纸面
    z_press = -0.006   # 最重压

    r_clamped = max(r_min_m, min(r_max_m, r_meters))
    t = (r_clamped - r_min_m) / (r_max_m - r_min_m)
    return z_touch + t * (z_press - z_touch)


def generate_gcode(global_points, image_size, alpha=0.04, beta=0.5,
                   rz_func=None, z_safe=0.03, feedrate_draw=2000, feedrate_travel=5000,
                   curve_points=10):
    """
    生成 GCode 字符串。自动合并连续的 pen_state=0 笔画为连贯路径。

    参数:
        global_points: make_global_skel() 的输出
        image_size:    画布尺寸
        alpha:         字符缩放 (米)，如 0.04 = 4cm 宽的字
        beta:          笔宽缩放因子
        rz_func:       r(m) → z(m) 函数
        z_safe:        安全高度 (米)
        feedrate_draw: 书写速度 (mm/min)
        feedrate_travel: 移动速度 (mm/min)
        curve_points:  每条贝塞尔的采样点数 (越小越简洁)
    """
    if rz_func is None:
        rz_func = default_rz_func

    scale = alpha / image_size  # 像素 → 米
    to_mm = lambda px, py: (px * scale * 1000, py * scale * 1000)

    lines = []
    lines.append("; GCode generated by CalliRewrite GCode Generator")
    lines.append(f"; image_size={image_size}, alpha={alpha}, beta={beta}")
    lines.append("G21 ; 毫米单位")
    lines.append("G90 ; 绝对坐标")
    lines.append(f"G0 Z{z_safe * 1000:.2f} F{feedrate_travel}")
    lines.append("")

    # ---- 第一步：按 pen_state 分组，合并连续 draw 笔画 ----
    segments = []  # [(is_draw, [points_px])]  points_px: list of (x, y, r)
    buf = []
    last_pen = -1

    for i, pt in enumerate(global_points):
        pen_state = pt['pen_state']
        p0 = np.array([pt['x0'], pt['y0']])
        p1 = np.array([pt['x1'], pt['y1']])
        p2 = np.array([pt['x2'], pt['y2']])
        curve = discretize_bezier(p0, p1, p2, num_points=curve_points)

        r_start = global_points[i - 1]['r'] if i > 0 else pt['r']
        r_end = pt['r']
        r_vals = np.linspace(r_start, r_end, len(curve))

        # 合并为 (x, y, r) 三元组
        pts_with_r = [(curve[k, 0], curve[k, 1], float(r_vals[k])) for k in range(len(curve))]

        if pen_state != last_pen and buf:
            segments.append((last_pen == 0, buf))
            buf = []

        buf.extend(pts_with_r)
        last_pen = pen_state

    if buf:
        segments.append((last_pen == 0, buf))

    # ---- 第二步：输出 GCode ----
    last_x, last_y = None, None

    for is_draw, pts in segments:
        if not pts:
            continue

        if is_draw:
            # ---- 连续画笔画：一条流畅路径 ----
            for j, (px, py, r_val) in enumerate(pts):
                x_mm, y_mm = to_mm(px, py)
                z_mm = rz_func(r_val * alpha * beta) * 1000

                if j == 0:
                    # 段首：先移到起点，再下笔
                    if last_x is not None:
                        lines.append(f"G0 X{x_mm:.3f} Y{y_mm:.3f} ; ->段起点")
                    lines.append(f"G0 Z{z_mm:.3f} ; 下笔")
                else:
                    lines.append(f"G1 X{x_mm:.3f} Y{y_mm:.3f} Z{z_mm:.3f} F{feedrate_draw}")

                last_x, last_y = x_mm, y_mm
        else:
            # ---- 抬笔移动 ----
            # 只取终点就够了
            px, py, _ = pts[-1]
            x_mm, y_mm = to_mm(px, py)
            lines.append(f"G0 Z{z_safe * 1000:.2f} ; 抬笔")
            lines.append(f"G0 X{x_mm:.3f} Y{y_mm:.3f} ; ->新起点")
            last_x, last_y = x_mm, y_mm

    # 结束
    lines.append(f"G0 Z{z_safe * 1000:.2f} ; 回安全高度")
    lines.append("M2 ; 程序结束")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="将 CalliRewrite .npz 笔画数据转为 GCode")
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入 .npz 文件路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出 .gcode 文件路径 (默认: 同输入名)')
    parser.add_argument('--alpha', type=float, default=0.04,
                        help='字符物理宽度 (米), default=0.04')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='笔宽缩放因子, default=0.5')
    parser.add_argument('--z-safe', type=float, default=0.03,
                        help='安全高度 (米), default=0.03')
    parser.add_argument('--feedrate-draw', type=int, default=2000,
                        help='书写速度 (mm/min), default=2000')
    parser.add_argument('--feedrate-travel', type=int, default=5000,
                        help='空移速度 (mm/min), default=5000')
    parser.add_argument('--min-window', type=int, default=32,
                        help='最小窗口大小, default=32')
    parser.add_argument('--raster-size', type=int, default=128,
                        help='光栅大小, default=128')
    parser.add_argument('--curve-points', type=int, default=8,
                        help='每条贝塞尔曲线采样点数 (越小越简洁), default=8')
    args = parser.parse_args()

    # 加载数据
    print(f"Loading: {args.input}")
    data = np.load(args.input, allow_pickle=True)
    strokes_data = data['strokes_data']
    init_cursors = data['init_cursors']
    image_size = int(data['image_size'])
    round_length = list(data['round_length'])

    print(f"  strokes_data: {strokes_data.shape}")
    print(f"  init_cursors: {init_cursors.shape}")
    print(f"  image_size: {image_size}")
    print(f"  round_length: {round_length}")

    # 转为全局坐标
    print("Converting to global coordinates...")
    global_points = make_global_skel(
        strokes_data, init_cursors, image_size, round_length,
        min_window_size=args.min_window,
        raster_size=args.raster_size,
    )
    print(f"  Total strokes: {len(global_points)}")
    draw_count = sum(1 for p in global_points if p['pen_state'] == 0)
    print(f"  Draw strokes: {draw_count}, Pen-up: {len(global_points) - draw_count}")

    # 生成 GCode
    print("Generating GCode...")
    gcode = generate_gcode(
        global_points, image_size,
        alpha=args.alpha,
        beta=args.beta,
        z_safe=args.z_safe,
        feedrate_draw=args.feedrate_draw,
        feedrate_travel=args.feedrate_travel,
        curve_points=args.curve_points,
    )

    # 保存
    output_path = args.output
    if output_path is None:
        base = os.path.splitext(args.input)[0]
        output_path = base + '.gcode'

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(gcode)

    print(f"Saved GCode to: {output_path}")
    print(f"  Lines: {len(gcode.splitlines())}")
    print("Done!")


if __name__ == '__main__':
    main()
