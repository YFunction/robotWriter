import cv2
import numpy as np
import argparse
import os

def generate_sketch(image_path, method='pencil', post_blur=1):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    
    if method == 'canny':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred3 = cv2.GaussianBlur(gray, (3,3), 0)
        blurred5 = cv2.GaussianBlur(gray, (5,5), 0)
        blurred7 = cv2.GaussianBlur(gray, (7,7), 0)

        def count_edges(img, low=50, high=150):
            edges = cv2.Canny(img, low, high)
            return np.count_nonzero(edges)

        count3 = abs(3500 - count_edges(blurred3))
        count5 = abs(3500 - count_edges(blurred5))
        count7 = abs(3500 - count_edges(blurred7))
        print(count3, count5, count7)
        blurred = blurred3
        if count5 < count3 and count5 < count7 :
            blurred = blurred5
        if count7 < count3 and count7 < count5 :
            blurred = blurred7

        edges = cv2.Canny(blurred, 25, 75)
        sketch = cv2.bitwise_not(edges)
    elif method == 'pencil':
        sketch_gray, _ = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        sketch = cv2.bitwise_not(sketch_gray)
    else:
        raise ValueError("method 必须是 'canny' 或 'pencil'")

    # 后处理：高斯模糊 + 二值化，减少零碎边缘
    if post_blur > 0:
        sketch = cv2.GaussianBlur(sketch, (post_blur, post_blur), 0)
    _, sketch = cv2.threshold(sketch, 127, 255, cv2.THRESH_BINARY)
    return sketch


def sketch_to_gcode(sketch_img, output_path, machine_width=200, machine_height=200,
                    safe_z=5, work_z=-2, feedrate=1000, plunge_rate=500,
                    min_contour_area=50, simplify_epsilon=0.005):
    """
    将简笔画图像（白底黑线）转换为 G-code
    sketch_img: 二值化的简笔画图像（numpy 数组，单通道）
    output_path: 输出 .gcode 文件路径
    machine_width, machine_height: 机器工作范围（毫米）
    safe_z: 抬刀高度
    work_z: 工作平面 Z 坐标
    feedrate: 走刀速度 (mm/min)
    plunge_rate: 下刀速度
    min_contour_area: 最小轮廓面积，用于过滤噪点
    simplify_epsilon: 轮廓简化精度（相对于轮廓周长的比例），设为 0 则不做简化
    """
    # 确保图像是二值化的（线条为黑色(0)，背景为白色(255)）
    # 但 findContours 需要白色前景，所以反转一下
    _, binary = cv2.threshold(sketch_img, 127, 255, cv2.THRESH_BINARY_INV)

    # 查找轮廓
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # 过滤小轮廓（噪点）
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
    print(f"找到 {len(valid_contours)} 条有效轮廓")

    if not valid_contours:
        print("警告：没有找到有效轮廓，G-code 将为空。")
        with open(output_path, 'w') as f:
            f.write("")
        return

    # 图像尺寸
    h, w = sketch_img.shape[:2]
    scale_x = machine_width / w
    scale_y = machine_height / h

    # 准备 G-code
    gcode = []
    # gcode.append('; 由 sketch_to_gcode.py 生成')
    gcode.append('G21')
    gcode.append('G90')
    gcode.append(f'G1 F{feedrate}')

    for cnt in valid_contours:
        # 简化轮廓以减少 G-code 行数（可选） 多边形处理
        if simplify_epsilon > 0:
            epsilon = 0.001 * cv2.arcLength(cnt, True)
            cnt = cv2.approxPolyDP(cnt, epsilon, True)

        # 获取起始点
        first_pt = cnt[0][0]
        start_x = first_pt[0] * scale_x
        # Y 轴翻转：图像原点在左上，Y向下；机器原点通常在左下，Y向上
        start_y = (h - first_pt[1]) * scale_y

        # 抬刀并移动到起始点
        gcode.append(f'G0 Z{safe_z}') # ; 抬刀
        gcode.append(f'G0 X{(start_x):.3f} Y{(start_y):.3f}') # 移动到起始点
        gcode.append(f'G1 Z{work_z} F{plunge_rate}') # 下刀

        # 沿轮廓走刀，每条 G1 都带 Z（与 write 管线一致）
        for point in cnt[1:]:  # 跳过第一个点
            x = point[0][0] * scale_x 
            y = (h - point[0][1]) * scale_y
            gcode.append(f'G1 X{x:.3f} Y{y:.3f} Z{work_z}')

        # 轮廓结束，抬刀（下一条轮廓会再次抬刀，这里可以不抬，但为了清晰可选）
        gcode.append(f'G0 Z{safe_z}')

    # 最后抬刀到安全高度（不关电机，保持上电）
    gcode.append(f'G0 Z{safe_z}')
    gcode.append('; -- 完成 --')

    # 写入文件
    with open(output_path, 'w') as f:
        f.write('\n'.join(gcode))

    print(f"G-code 已保存至: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='将人脸照片转换为简笔画并生成 G-code')
    parser.add_argument('input', help='输入图片路径 (JPG/PNG等)')
    parser.add_argument('output', help='输出 G-code 文件路径')
    parser.add_argument('--method', choices=['canny', 'pencil'], default='canny',
                        help='简笔画生成方法: canny (边缘检测) 或 pencil (铅笔素描)')
    parser.add_argument('--width', type=float, default=80, help='机器工作宽度 (mm)')
    parser.add_argument('--height', type=float, default=200, help='机器工作高度 (mm)')
    parser.add_argument('--safe_z', type=float, default=5, help='抬刀高度 (mm)')
    parser.add_argument('--feed', type=float, default=1000, help='走刀速度 (mm/min)')
    parser.add_argument('--plunge', type=float, default=500, help='下刀速度 (mm/min)')
    parser.add_argument('--min_area', type=float, default=10, help='最小轮廓面积，用于过滤噪点')
    parser.add_argument('--simplify', type=float, default=0.01,
                        help='轮廓简化精度（相对于轮廓周长比例，0表示不简化）')

    args = parser.parse_args()

    # 生成简笔画
    print(f"正在使用 {args.method} 方法生成简笔画...")
    sketch = generate_sketch(args.input, method=args.method)

    # 可选：保存中间简笔画图像用于检查
    base, ext = os.path.splitext(args.output)
    sketch_preview = base + '_sketch.png'
    cv2.imwrite(sketch_preview, sketch)
    print(f"简笔画预览已保存至: {sketch_preview}")

    # 转换为 G-code
    sketch_to_gcode(
        sketch_img=sketch,
        output_path=args.output,
        machine_width=args.width,
        machine_height=args.height,
        safe_z=args.safe_z,
        work_z=0,
        feedrate=args.feed,
        plunge_rate=args.plunge,
        min_contour_area=args.min_area,
        simplify_epsilon=args.simplify
    )

if __name__ == '__main__':
    main()