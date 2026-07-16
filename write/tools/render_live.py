#!/usr/bin/env python3
"""
实时渲染 Phase 1/2 npz 笔画 — 二次贝塞尔曲线动画
用法:
  python render_live.py 1.npz                    # 单张动画
  python render_live.py 1.npz --speed 2          # 2倍速
  python render_live.py tools/ --max 5 --save    # 批量保存GIF
"""

import os
import sys
import argparse
import time
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def load_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    return {
        'strokes': data['strokes_data'],
        'cursors': data['init_cursors'],
        'img_size': int(data['image_size']),
        'rounds': list(data['round_length']),
    }


def strokes_to_global(skel):
    """转为全局像素坐标的贝塞尔控制点列表"""
    strokes = skel['strokes']
    cursors = skel['cursors']
    img_sz = skel['img_size']
    points = []
    offset = 0

    for ri, rlen in enumerate(skel['rounds']):
        cursor = cursors[ri % len(cursors)]
        cx, cy = cursor[0] * img_sz, cursor[1] * img_sz

        for j in range(int(rlen)):
            idx = offset + j
            if idx >= len(strokes):
                break
            s = strokes[idx]
            pen_state = s[0]
            half = img_sz / 2.0
            points.append((
                pen_state,
                cx + s[1] * half, cy + s[2] * half,    # P0
                cx + s[3] * half, cy + s[4] * half,    # P1
                cx + s[5] * half, cy + s[6] * half,    # P2
            ))
        offset += int(rlen)
    return points


def bezier_points(p0, p1, p2, n=20):
    """采样二次贝塞尔曲线上的点"""
    t = np.linspace(0, 1, n)
    x = (1-t)**2 * p0[0] + 2*(1-t)*t * p1[0] + t**2 * p2[0]
    y = (1-t)**2 * p0[1] + 2*(1-t)*t * p1[1] + t**2 * p2[1]
    return list(zip(x, y))


def render_to_image(global_pts, img_size=256, bg=255, fg=0, line_w=3):
    """渲染到 PIL Image"""
    img = Image.new('L', (img_size, img_size), bg)
    draw = ImageDraw.Draw(img)
    for pt in global_pts:
        _, x0, y0, x1, y1, x2, y2 = pt
        curve = bezier_points((x0, y0), (x1, y1), (x2, y2))
        for i in range(len(curve) - 1):
            draw.line([curve[i], curve[i+1]], fill=fg, width=line_w)
    return img


def realtime_draw(npz_path, speed=1, save_gif=False):
    """实时动画渲染"""
    skel = load_npz(npz_path)
    global_pts = strokes_to_global(skel)
    img_sz = skel['img_size']

    # 提取所有贝塞尔曲线采样点
    all_curves = []
    for pt in global_pts:
        _, x0, y0, x1, y1, x2, y2 = pt
        all_curves.append(bezier_points((x0, y0), (x1, y1), (x2, y2), n=15))

    total_segments = sum(len(c) - 1 for c in all_curves)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, img_sz)
    ax.set_ylim(img_sz, 0)  # 翻转Y轴
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout(pad=0)

    line, = ax.plot([], [], 'k-', lw=2)
    title = ax.set_title('', fontsize=10)

    drawn = []
    segment_idx = 0
    curve_idx = 0
    point_idx = 1

    durations = []
    last_time = time.time()

    def animate(frame):
        nonlocal segment_idx, curve_idx, point_idx, last_time

        dt = time.time() - last_time
        if dt > 0:
            durations.append(dt)
        last_time = time.time()

        curves_to_add = max(1, int(speed * 3))

        for _ in range(curves_to_add):
            if curve_idx >= len(all_curves):
                break
            curve = all_curves[curve_idx]
            if point_idx < len(curve):
                drawn.append(curve[point_idx - 1])
                drawn.append(curve[point_idx])
                point_idx += 1
            if point_idx >= len(curve):
                curve_idx += 1
                point_idx = 1

        if drawn:
            xs, ys = zip(*drawn) if drawn else ([], [])
            line.set_data(xs, ys)

        done = curve_idx >= len(all_curves)
        pct = min(100, (curve_idx / len(all_curves) * 100))
        avg_fps = len(durations) / sum(durations) if durations else 0
        title.set_text(f'{os.path.basename(npz_path)}  {pct:.0f}%  '
                       f'[{curve_idx}/{len(all_curves)}]  ~{avg_fps:.0f}fps')

        if done:
            ani.event_source.stop()
            print(f'\n  完成! {len(all_curves)} 条曲线, '
                  f'平均 {avg_fps:.1f} fps')
            if save_gif:
                gif_path = npz_path.replace('.npz', '_anim.gif')
                print(f'  正在保存 GIF...')
                # 用已有点重新渲染做 GIF
                save_final = render_to_image(global_pts, img_sz, line_w=3)
                save_final.save(gif_path.replace('_anim.gif', '_final.png'))

        return line, title

    ani = animation.FuncAnimation(
        fig, animate, frames=None, interval=20,
        blit=False, cache_frame_data=False
    )

    basename = os.path.basename(npz_path).replace('.npz', '')
    plt.suptitle(f'Render: {basename}', fontsize=12)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="实时渲染笔画动画")
    parser.add_argument('input', type=str, help='npz 文件路径')
    parser.add_argument('--speed', type=float, default=1.0, help='播放速度倍率')
    parser.add_argument('--save', action='store_true', help='保存最终渲染图片')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"文件不存在: {args.input}")
        return

    # 先保存一张静态渲染图
    skel = load_npz(args.input)
    pts = strokes_to_global(skel)
    img = render_to_image(pts, skel['img_size'], line_w=3)
    static_out = args.input.replace('.npz', '_render.png')
    img.save(static_out)
    print(f'静态渲染: {static_out}')

    # 实时动画
    realtime_draw(args.input, speed=args.speed, save_gif=args.save)


if __name__ == '__main__':
    main()
