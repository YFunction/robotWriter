#!/usr/bin/env python3
"""
将 Phase 1/2 的 npz 笔画数据渲染为图片（二次贝塞尔曲线）
用法:
  python render_strokes.py 1.npz                    # 单张
  python render_strokes.py 1.npz --output out.png   # 指定输出
  python render_strokes.py tools/ --max 5            # 批量
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image, ImageDraw


def load_npz(npz_path):
    """加载 Phase 1/2 输出的 npz 文件"""
    data = np.load(npz_path, allow_pickle=True)
    return {
        'strokes': data['strokes_data'],       # (N, 7)
        'cursors': data['init_cursors'],        # (R, 2)
        'img_size': int(data['image_size']),    # int
        'rounds': list(data['round_length']),   # list of ints
        'width': float(data.get('init_width', 0.01)),
    }


def strokes_to_global(skel):
    """将 strokes_data 转为全局像素坐标的贝塞尔曲线控制点"""
    strokes = skel['strokes']
    cursors = skel['cursors']
    img_sz = skel['img_size']

    points = []  # list of (pen_state, x0,y0, x1,y1, x2,y2)  in pixels
    offset = 0

    for ri, rlen in enumerate(skel['rounds']):
        cursor = cursors[ri % len(cursors)]
        cx, cy = cursor[0] * img_sz, cursor[1] * img_sz

        for j in range(int(rlen)):
            idx = offset + j
            if idx >= len(strokes):
                break
            s = strokes[idx]

            pen_state = s[0]  # pen_up flag

            # 二次贝塞尔: P0=起点, P1=控制点, P2=终点
            # s[1:3] = 起点相对偏移 (dx, dy) → [-1, 1]
            # s[3:5] = 控制点相对偏移
            # s[5:7] = 终点相对偏移
            dx, dy   = s[1], s[2]
            ddx, ddy = s[3], s[4]
            dddx, dddy = s[5], s[6]

            # 转为全局像素坐标 (窗口大小 = img_sz)
            window = img_sz
            half_win = window / 2.0

            # 解归一化: 从 [-1,1] 映射到像素坐标
            x0 = cx + dx * half_win
            y0 = cy + dy * half_win
            x1 = cx + ddx * half_win
            y1 = cy + ddy * half_win
            x2 = cx + dddx * half_win
            y2 = cy + dddy * half_win

            points.append((pen_state, x0, y0, x1, y1, x2, y2))

        offset += int(rlen)

    return points


def render_quadratic_bezier(draw, p0, p1, p2, color=0, width=3):
    """在 PIL ImageDraw 上绘制二次贝塞尔曲线"""
    # 采样点
    steps = max(5, int(np.linalg.norm(np.array(p2) - np.array(p0)) / 2))
    t = np.linspace(0, 1, steps)
    pts = []
    for ti in t:
        x = (1 - ti)**2 * p0[0] + 2 * (1 - ti) * ti * p1[0] + ti**2 * p2[0]
        y = (1 - ti)**2 * p0[1] + 2 * (1 - ti) * ti * p1[1] + ti**2 * p2[1]
        pts.append((x, y))

    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=width)


def render_image(skel, out_path, bg_color=255, stroke_color=0, line_width=2,
                  show_handles=False):
    """将笔画数据渲染为 PNG 图片"""
    img_sz = skel['img_size']
    img = Image.new('L', (img_sz, img_sz), color=bg_color)
    draw = ImageDraw.Draw(img)

    global_pts = strokes_to_global(skel)

    for pt in global_pts:
        _, x0, y0, x1, y1, x2, y2 = pt

        render_quadratic_bezier(draw, (x0, y0), (x1, y1), (x2, y2),
                                color=stroke_color, width=line_width)

        if show_handles:
            # 画控制点标记
            draw.ellipse([x1-2, y1-2, x1+2, y1+2], fill=128)
            draw.line([(x0, y0), (x1, y1)], fill=180, width=1)
            draw.line([(x1, y1), (x2, y2)], fill=180, width=1)

    img.save(out_path, 'PNG')
    print(f"  已保存: {out_path}  ({img_sz}x{img_sz})")
    return img


def render_color_image(skel, out_path, bg_color=(255,255,255)):
    """渲染为彩色图片，每轮不同颜色"""
    colors = [
        (220, 50, 50), (50, 150, 50), (50, 50, 220),
        (200, 150, 0), (150, 0, 200), (0, 150, 200),
        (200, 100, 50), (100, 50, 200), (50, 200, 100),
        (200, 50, 150),
    ]
    img_sz = skel['img_size']
    img = Image.new('RGB', (img_sz, img_sz), color=bg_color)
    draw = ImageDraw.Draw(img)

    global_pts = strokes_to_global(skel)
    offset = 0
    round_idx = 0

    for pt in global_pts:
        _, x0, y0, x1, y1, x2, y2 = pt

        color = colors[round_idx % len(colors)]
        render_quadratic_bezier(draw, (x0, y0), (x1, y1), (x2, y2),
                                color=color, width=3)

    img.save(out_path, 'PNG')
    print(f"  已保存: {out_path}  ({img_sz}x{img_sz})")


def main():
    parser = argparse.ArgumentParser(description="渲染 Phase 1/2 笔画为图片")
    parser.add_argument('input', type=str, help='npz 文件或目录')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出图片路径')
    parser.add_argument('--max', type=int, default=None,
                        help='最多处理文件数')
    parser.add_argument('--color', action='store_true',
                        help='彩色渲染（每轮不同颜色）')
    parser.add_argument('--line-width', type=int, default=2,
                        help='线宽 (default=2)')
    parser.add_argument('--handles', action='store_true',
                        help='显示贝塞尔控制点')
    args = parser.parse_args()

    # 收集 npz 文件
    if os.path.isdir(args.input):
        npz_files = sorted(
            [os.path.join(args.input, f) for f in os.listdir(args.input)
             if f.endswith('.npz')],
            key=lambda x: int(os.path.basename(x).replace('.npz', ''))
            if os.path.basename(x).replace('.npz', '').isdigit() else 0
        )
        if args.max:
            npz_files = npz_files[:args.max]
    else:
        npz_files = [args.input]

    out_dir = args.output if args.output and os.path.isdir(args.output) else \
              os.path.join(os.path.dirname(npz_files[0]), 'rendered')
    os.makedirs(out_dir, exist_ok=True)

    for i, npz_path in enumerate(npz_files):
        try:
            skel = load_npz(npz_path)
        except Exception as e:
            print(f"[{i+1}/{len(npz_files)}] 跳过 {npz_path}: {e}")
            continue

        basename = os.path.basename(npz_path).replace('.npz', '')
        if args.output and not os.path.isdir(args.output):
            out_path = args.output
            os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        else:
            suffix = '_color' if args.color else '_render'
            out_path = os.path.join(out_dir, f'{basename}{suffix}.png')

        print(f"[{i+1}/{len(npz_files)}] {basename} → ", end='')
        if args.color:
            render_color_image(skel, out_path)
        else:
            render_image(skel, out_path, line_width=args.line_width,
                         show_handles=args.handles)


if __name__ == '__main__':
    main()
