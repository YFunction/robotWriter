# SimplePipe.py
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.interpolate import splprep, splev

# 导入 SegFace 接口
from run_single import get_segface_mask

# ── MediaPipe 新 Tasks API 初始化 ──
_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_landmarker.task')
_base_options = mp_python.BaseOptions(model_asset_path=_model_path)
_face_landmarker_options = vision.FaceLandmarkerOptions(
    base_options=_base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
)
face_landmarker = vision.FaceLandmarker.create_from_options(_face_landmarker_options)

# ---------- 轮廓点索引（保持不变） ----------
LEFT_EYE_CONTOUR = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_CONTOUR = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
LEFT_EYELID_CREASE = [159, 158, 157, 173]
RIGHT_EYELID_CREASE = [386, 385, 384, 398]
# 外唇轮廓：从右侧嘴角(17)逆时针绕一圈回到同一点，避免闭合对角线穿过嘴巴
LIP_OUTER = [17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317,
             14, 87, 178, 88, 95, 78, 61, 146, 91, 181, 84, 17]
# 内唇分为上下两条独立的开放曲线，避免闭合样条在中间产生竖线
LIP_INNER_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415]   # 上唇内缘（左→右）
LIP_INNER_LOWER = [308, 324, 318, 402, 317, 14, 87, 178, 88, 95]   # 下唇内缘（右→左）
FACE_OVAL = [284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
             378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
             162, 21]

# 将脸型轮廓拆分为多段，每段有重叠，使曲线更自然柔和
# 不含额头段，避免与头发区域重叠
FACE_OVAL_SEGMENTS = [
    # 右脸轮廓（太阳穴 → 下巴右侧），含少许重叠
    [284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400],
    # 下巴（右下巴 → 左下巴），与左右脸有重叠
    [397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172],
    # 左脸轮廓（下巴左侧 → 太阳穴），含少许重叠
    [377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162],
]
NOSE_CUSTOM_LOOP = [196, 3, 134, 115, 219, 240, 60, 20, 94, 250, 290, 460, 439, 344, 363, 248, 419]
LEFT_EAR_CONTOUR = [234, 127, 162, 21, 54, 103, 67, 109, 10]
RIGHT_EAR_CONTOUR = [454, 323, 361, 288, 397, 365, 379]

def generate_ear_shape(anchor, face_center_x, ear_height=50):
    """
    基于脸部轮廓锚点生成耳朵轮廓（C 形曲线）。
    耳朵从锚点向远离脸部中心的方向自然外扩，贴合脸部外边沿。
    不使用额外的耳朵识别库。

    参数:
        anchor: (x, y) 脸部轮廓外边沿上的附着点
        face_center_x: 脸部中心的 x 坐标，用于自动判断耳朵外扩方向
        ear_height: 耳朵高度（像素）

    返回:
        (outer_contour, inner_contour): 外耳轮廓点列表和内耳轮廓点列表
    """
    ax, ay = int(anchor[0]), int(anchor[1])
    # 自动判断外扩方向：远离脸部中心
    direction = 1 if ax > face_center_x else -1

    ear_width = ear_height * 0.48
    top_y = ay - int(ear_height * 0.52)
    bottom_y = ay + int(ear_height * 0.48)

    # ---- 外耳轮廓（C 形弧线，从脸部边缘外扩）----
    outer_contour = [
        (ax, top_y),                                                       # 上附着点（紧贴脸缘）
        (int(ax + direction * ear_width * 0.50), top_y + int(ear_height * 0.10)),
        (int(ax + direction * ear_width * 0.78), top_y + int(ear_height * 0.24)),
        (int(ax + direction * ear_width), ay),                              # 最外点
        (int(ax + direction * ear_width * 0.68), bottom_y - int(ear_height * 0.10)),
        (int(ax + direction * ear_width * 0.35), bottom_y - int(ear_height * 0.04)),
        (ax, bottom_y),                                                     # 下附着点（紧贴脸缘）
    ]

    # ---- 内耳轮廓（耳廓内部反 C 形）----
    inner_contour = [
        (int(ax + direction * ear_width * 0.25), top_y + int(ear_height * 0.16)),
        (int(ax + direction * ear_width * 0.50), top_y + int(ear_height * 0.28)),
        (int(ax + direction * ear_width * 0.55), ay),
        (int(ax + direction * ear_width * 0.40), bottom_y - int(ear_height * 0.12)),
        (int(ax + direction * ear_width * 0.18), bottom_y - int(ear_height * 0.08)),
    ]

    return outer_contour, inner_contour


# def catmull_rom_spline(points, num_points=100):
#     if len(points) < 4:
#         return points
#     pts = np.array(points, dtype=np.float32)
#     n = len(pts)
#     pts_ext = np.vstack([pts[-2], pts[-1], pts, pts[0], pts[1]])
#     interpolated = []
#     for i in range(2, len(pts_ext) - 2):
#         p0, p1, p2, p3 = pts_ext[i - 2:i + 2]
#         for t in np.linspace(0, 1, num_points):
#             t2 = t * t
#             t3 = t2 * t
#             x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
#                        (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
#                        (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
#             y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
#                        (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
#                        (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
#             interpolated.append([x, y])
#     return np.array(interpolated, dtype=np.int32)
#
#
# def draw_smooth_curve(canvas, points, color=(0, 0, 0), thickness=2, closed=True):
#     if len(points) < 3:
#         return
#     smooth_pts = catmull_rom_spline(points, num_points=20)
#     if closed:
#         smooth_pts = np.vstack([smooth_pts, smooth_pts[0]])
#     cv2.polylines(canvas, [smooth_pts], isClosed=closed, color=color, thickness=thickness)

def catmull_rom_spline(points, num_points=100, closed=True):
    """计算 Catmull-Rom 样条插值点"""
    if len(points) < 2:
        return np.array(points, dtype=np.int32)
    if len(points) == 2:
        # 线性插值
        t = np.linspace(0, 1, num_points)
        p0, p1 = points
        interp = np.outer(1 - t, p0) + np.outer(t, p1)
        return interp.astype(np.int32)

    pts = np.array(points, dtype=np.float32)
    n = len(pts)

    if closed:
        # 闭合曲线：首尾各扩展两个点
        pts_ext = np.vstack([pts[-2], pts[-1], pts, pts[0], pts[1]])
        start, end = 2, len(pts_ext) - 2
        # 取点方式：i-2, i-1, i, i+1
        def get_segment(i):
            return pts_ext[i-2:i+2]
    else:
        # 非闭合曲线：端点镜像扩展（各扩展一个点，确保曲线端点不折返）
        start_mirror = pts[0] + (pts[0] - pts[1])
        end_mirror = pts[-1] + (pts[-1] - pts[-2])
        pts_ext = np.vstack([start_mirror, pts, end_mirror])
        start, end = 2, len(pts_ext) - 2
        # 同样取四点
        def get_segment(i):
            return pts_ext[i-2:i+2]

    interpolated = []
    for i in range(start, end):
        p0, p1, p2, p3 = get_segment(i)  # 四点一定存在，因为 i 范围保证
        for t in np.linspace(0, 1, num_points):
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            interpolated.append([x, y])

    return np.array(interpolated, dtype=np.int32)


def draw_smooth_curve(canvas, points, color=(0, 0, 0), thickness=2, closed=True):
    if len(points) < 3:
        # 点太少直接画线或不画
        if len(points) == 2:
            cv2.line(canvas, points[0], points[1], color, thickness)
        return
    smooth_pts = catmull_rom_spline(points, num_points=20, closed=closed)
    if len(smooth_pts) == 0:
        return
    cv2.polylines(canvas, [smooth_pts], isClosed=closed, color=color, thickness=thickness)

def draw_nose(canvas, points, thickness=2):
    nose_loop_pts = [points[i] for i in NOSE_CUSTOM_LOOP if i in points]
    if len(nose_loop_pts) >= 3:
        draw_smooth_curve(canvas, nose_loop_pts, color=(0, 0, 0), thickness=thickness, closed=True)
    else:
        cv2.polylines(canvas, [np.array(nose_loop_pts)], True, (0, 0, 0), thickness)


# ========== 凌乱笔触：多笔叠描模拟手绘效果 ==========
# 核心思路：对每条目标曲线，生成多条方向相近、略有重合但不完全相同的
# 短曲线叠加勾勒，模拟画家反复描摹、每笔略有偏差的"凌乱笔触"。


def compute_curve_normals(pts, closed=True):
    """
    计算折线各点处的单位法向量（曲线切线逆时针旋转 90°）。
    使用中心差分计算切线，闭合曲线首尾衔接。
    """
    n = len(pts)
    if n < 2:
        return np.zeros((n, 2), dtype=np.float32)

    pts_f = pts.astype(np.float32)
    tangents = np.zeros((n, 2), dtype=np.float32)

    if closed and n >= 3:
        for i in range(n):
            prev_i = (i - 1) % n
            next_i = (i + 1) % n
            tangents[i] = pts_f[next_i] - pts_f[prev_i]
    else:
        tangents[0] = pts_f[1] - pts_f[0]
        tangents[-1] = pts_f[-1] - pts_f[-2]
        if n > 2:
            tangents[1:-1] = pts_f[2:] - pts_f[:-2]

    mag = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8
    tangents /= mag

    # 法向量 = 切线逆时针旋转 90°
    normals = np.zeros_like(tangents)
    normals[:, 0] = -tangents[:, 1]
    normals[:, 1] = tangents[:, 0]
    return normals


def _random_walk_offsets(length, offset_std, rng):
    """生成一条平滑随机游走偏移序列，模拟手绘线条的缓慢漂移。"""
    offsets = np.zeros(length, dtype=np.float32)
    offsets[0] = rng.randn() * offset_std * 0.6
    for i in range(1, length):
        offsets[i] = offsets[i - 1] + rng.randn() * offset_std * 0.25
    return np.clip(offsets, -offset_std * 2.5, offset_std * 2.5)


def draw_messy_sketch_curve(canvas, points, color=(0, 0, 0), thickness=1,
                             closed=True, num_strokes=5, offset_std=2.5,
                             segment_range=(0.3, 0.8), jitter_std=0.7, rng=None):
    """
    凌乱笔触曲线 —— 多条短曲线叠加勾勒同一条目标曲线。
    
    每条笔触：
      1) 随机选取目标曲线的一段（segment_range 控制每笔覆盖比例）
      2) 沿曲线法向做平滑随机游走偏移（模拟每笔走位偏差）
      3) 各点加高斯抖动（模拟手抖）
      4) 多条笔触重叠部分自然加深，形成素描质感
    
    参数:
        canvas:        画布
        points:        原始关键点列表 [(x,y), ...]
        color:         线条颜色
        thickness:     单笔粗细（建议 1，叠加自然变深）
        closed:        曲线是否闭合
        num_strokes:   叠笔数量
        offset_std:    法向偏移标准差（像素），越大越"凌乱"
        segment_range: 每笔覆盖曲线比例 (min, max)
        jitter_std:    点抖动标准差（像素）
        rng:           随机数生成器
    """
    if len(points) < 3:
        if len(points) == 2:
            cv2.line(canvas, tuple(points[0]), tuple(points[1]), color, thickness)
        return

    if rng is None:
        rng = np.random.RandomState()

    # 计算稠密平滑目标曲线
    smooth_pts = catmull_rom_spline(points, num_points=30, closed=closed)
    if len(smooth_pts) < 3:
        return

    normals = compute_curve_normals(smooth_pts, closed=closed)
    n_total = len(smooth_pts)
    min_frac, max_frac = segment_range

    for _ in range(num_strokes):
        # 随机选取目标曲线的一段
        seg_frac = rng.uniform(min_frac, max_frac)
        start_frac = rng.uniform(0.0, max(0.001, 1.0 - seg_frac))

        start_idx = int(start_frac * n_total)
        end_idx = int((start_frac + seg_frac) * n_total)
        end_idx = min(n_total, max(start_idx + 3, end_idx))

        seg_pts = smooth_pts[start_idx:end_idx].astype(np.float32)
        seg_normals = normals[start_idx:end_idx]
        m = len(seg_pts)
        if m < 2:
            continue

        # 法向随机游走偏移
        offsets = _random_walk_offsets(m, offset_std, rng)
        messy_pts = seg_pts + seg_normals * offsets[:, np.newaxis]

        # 高斯抖动（已禁用）
        if jitter_std > 0:
            jitter = rng.randn(m, 2).astype(np.float32) * jitter_std
            messy_pts += jitter
        messy_pts = messy_pts.astype(np.int32)

        cv2.polylines(canvas, [messy_pts], isClosed=False,
                      color=color, thickness=thickness)


def draw_messy_sketch_brow(canvas, points, color=(0, 0, 0), thickness=1, rng=None):
    """
    眉毛专用凌乱笔触：更多（8-12笔）且更短的叠笔，偏移量和抖动更大，
    模拟素描中眉毛由大量交错短笔触组成的画法。
    """
    if len(points) < 2:
        return
    if rng is None:
        rng = np.random.RandomState()

    # 先插值得到稠密眉形曲线
    pts_arr = np.array(points, dtype=np.int32)
    if len(pts_arr) >= 3:
        try:
            tck, u = splprep([pts_arr[:, 0].astype(float),
                               pts_arr[:, 1].astype(float)],
                              s=0, k=min(2, len(pts_arr) - 1), per=0)
            u_new = np.linspace(0, 1, 50)
            x_new, y_new = splev(u_new, tck)
            dense = np.vstack([x_new, y_new]).T.astype(np.int32)
        except Exception:
            dense = pts_arr
    else:
        dense = pts_arr

    if len(dense) < 3:
        return

    normals = compute_curve_normals(dense, closed=False)
    n_total = len(dense)
    num_strokes = rng.randint(2, 4)
    offset_std = 1.5

    for _ in range(num_strokes):
        seg_frac = rng.uniform(0.5, 0.85)
        start_frac = rng.uniform(0.0, max(0.001, 1.0 - seg_frac))

        start_idx = int(start_frac * n_total)
        end_idx = int((start_frac + seg_frac) * n_total)
        end_idx = min(n_total, max(start_idx + 2, end_idx))

        seg_pts = dense[start_idx:end_idx].astype(np.float32)
        seg_normals = normals[start_idx:end_idx]
        m = len(seg_pts)
        if m < 2:
            continue

        offsets = _random_walk_offsets(m, offset_std, rng)
        messy_pts = seg_pts + seg_normals * offsets[:, np.newaxis]
        messy_pts = messy_pts.astype(np.int32)

        cv2.polylines(canvas, [messy_pts], isClosed=False,
                      color=color, thickness=thickness)


def draw_messy_sketch_circle(canvas, center, radius, color=(0, 0, 0), thickness=1,
                              num_strokes=4, offset_std=1.8, rng=None):
    """
    凌乱笔触圆弧 —— 多条重叠圆弧叠加勾勒虹膜轮廓，
    每段弧覆盖约 50-80% 圆周，法向略有偏移。
    """
    if radius < 2:
        return
    if rng is None:
        rng = np.random.RandomState()

    n_pts = max(40, int(8 * radius))
    angles = np.linspace(0, 2 * np.pi, n_pts)
    cx, cy = center
    circle_pts = np.column_stack([
        (cx + radius * np.cos(angles)).astype(np.int32),
        (cy + radius * np.sin(angles)).astype(np.int32)
    ])

    normals = compute_curve_normals(circle_pts, closed=True)
    n_total = len(circle_pts)

    for _ in range(num_strokes):
        seg_frac = rng.uniform(0.5, 0.85)
        start_frac = rng.uniform(0.0, 1.0 - seg_frac)

        start_idx = int(start_frac * n_total)
        end_idx = int((start_frac + seg_frac) * n_total)
        end_idx = min(n_total, max(start_idx + 4, end_idx))

        seg_pts = circle_pts[start_idx:end_idx].astype(np.float32)
        seg_normals = normals[start_idx:end_idx]
        m = len(seg_pts)
        if m < 2:
            continue

        offsets = _random_walk_offsets(m, offset_std, rng)
        messy_pts = seg_pts + seg_normals * offsets[:, np.newaxis]
        messy_pts = messy_pts.astype(np.int32)

        cv2.polylines(canvas, [messy_pts], isClosed=False,
                      color=color, thickness=thickness)


def extract_contours_from_mask(mask, class_id):
    """从分割 mask 中提取指定类别的二值图并返回轮廓列表"""
    binary = (mask == class_id).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def smooth_contour_points(contour, num_points=30):
    """稳健的轮廓平滑，失败时返回原始点"""
    pts = contour.squeeze()
    if pts.ndim != 2 or pts.shape[0] < 3:
        return pts if pts.ndim == 2 else pts.reshape(-1, 2)

    # 确保轮廓闭合
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    # 去重（防止 splprep 报错）
    _, idx = np.unique(pts, axis=0, return_index=True)
    pts = pts[np.sort(idx)]
    if len(pts) < 4:
        return pts

    try:
        tck, u = splprep([pts[:, 0], pts[:, 1]], s=0, per=1)
        u_new = np.linspace(0, 1, num_points)
        x_new, y_new = splev(u_new, tck)
        return np.vstack([x_new, y_new]).T.astype(np.int32)
    except Exception:
        # 失败时返回原始点（已确保闭合）
        return pts


def generate_streamline_fill(mask, class_id, spacing=14, step_size=2.5,
                              max_steps=300, min_len=20, smooth_sigma=12,
                              min_area=500):
    """
    在区域内部生成有规律的流线曲线，填充大片空白区域。
    
    原理：
    1. 计算距离变换的梯度（指向最近边界）
    2. 旋转 90° 得到平行于边界的流场方向
    3. 高斯平滑流场使其连续、有规律
    4. 在区域内规则放置种子点
    5. 从每个种子沿流场双向追踪，生成平滑曲线
    
    线条特点：有规律、不交叉、自然弯曲、不穿出区域、填充空白而非仅边缘。
    
    参数:
        mask: 分割 mask 数组
        class_id: 目标类别 ID
        spacing: 种子点间距（像素）
        step_size: 追踪步长（子像素精度）
        max_steps: 单向最大追踪步数
        min_len: 最短曲线长度（像素），短于此值丢弃
        smooth_sigma: 流场高斯平滑 sigma
        min_area: 最小区域面积
    返回:
        list of point arrays: 每条流线的点序列 [(N,2) ndarray, ...]
    """
    binary = (mask == class_id).astype(np.uint8) * 255
    if np.count_nonzero(binary) < min_area:
        return []

    h, w = binary.shape

    # 形态学闭运算填补小孔洞
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # ---- 1. 计算距离变换及其梯度 ----
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # Sobel 梯度（距离变换的梯度指向最近边界）
    grad_x = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=5)

    # 旋转 90° 得到平行于边界的流场: (gx, gy) -> (-gy, gx)
    flow_x = -grad_y
    flow_y = grad_x

    # ---- 2. 高斯平滑流场，使方向连续有规律 ----
    ksize = int(smooth_sigma * 4 + 1) | 1  # 确保奇数
    flow_x = cv2.GaussianBlur(flow_x, (ksize, ksize), smooth_sigma)
    flow_y = cv2.GaussianBlur(flow_y, (ksize, ksize), smooth_sigma)

    # 归一化流场
    mag = np.sqrt(flow_x ** 2 + flow_y ** 2) + 1e-8
    flow_x /= mag
    flow_y /= mag

    # 在区域外的流场置零
    mask_float = binary.astype(np.float32) / 255.0
    flow_x *= mask_float
    flow_y *= mask_float

    # ---- 3. 放置种子点（规则网格 + 随机抖动避免完全对齐） ----
    rng = np.random.RandomState(42)
    margin = spacing // 2
    seeds = []
    for y in range(margin, h - margin, spacing):
        for x in range(margin, w - margin, spacing):
            if binary[y, x] > 0:
                # 微小随机抖动
                jx = x + rng.uniform(-2, 2)
                jy = y + rng.uniform(-2, 2)
                jx = np.clip(jx, 0, w - 1)
                jy = np.clip(jy, 0, h - 1)
                if binary[int(jy), int(jx)] > 0:
                    seeds.append((jx, jy))

    if not seeds:
        return []

    # ---- 4. 从每个种子双向追踪流线 ----
    # 使用双线性插值获取流场方向
    def sample_flow(px, py):
        """双线性插值采样流场"""
        x0, y0 = int(np.floor(px)), int(np.floor(py))
        x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
        x0, y0 = max(x0, 0), max(y0, 0)

        fx = (x1 - px) * (y1 - py) * flow_x[y0, x0] + \
             (px - x0) * (y1 - py) * flow_x[y0, x1] + \
             (x1 - px) * (py - y0) * flow_x[y1, x0] + \
             (px - x0) * (py - y0) * flow_x[y1, x1]
        fy = (x1 - px) * (y1 - py) * flow_y[y0, x0] + \
             (px - x0) * (y1 - py) * flow_y[y0, x1] + \
             (x1 - px) * (py - y0) * flow_y[y1, x0] + \
             (px - x0) * (py - y0) * flow_y[y1, x1]
        return fx, fy

    def is_inside(px, py):
        """检查点是否在区域内"""
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            return binary[iy, ix] > 0
        return False

    def trace_streamline(start_x, start_y, direction):
        """从起点沿方向追踪，返回点列表"""
        pts = []
        px, py = float(start_x), float(start_y)
        sign = 1.0 if direction == 'forward' else -1.0

        for _ in range(max_steps):
            if not is_inside(px, py):
                break
            pts.append((px, py))

            fx, fy = sample_flow(px, py)
            mag_f = np.sqrt(fx ** 2 + fy ** 2)
            if mag_f < 0.01:
                break

            # RK2 (中点法) 提高精度
            nx = fx / mag_f * sign * step_size
            ny = fy / mag_f * sign * step_size

            # 半步
            mid_x = px + nx * 0.5
            mid_y = py + ny * 0.5
            if not is_inside(mid_x, mid_y):
                break

            fmx, fmy = sample_flow(mid_x, mid_y)
            mag_fm = np.sqrt(fmx ** 2 + fmy ** 2)
            if mag_fm < 0.01:
                break

            # 全步使用中点方向
            px += fmx / mag_fm * sign * step_size
            py += fmy / mag_fm * sign * step_size

        return pts

    # 已追踪区域（用于去重）
    traced_mask = np.zeros((h, w), dtype=bool)
    streamlines = []

    for sx, sy in seeds:
        if traced_mask[int(round(sy)), int(round(sx))]:
            continue

        # 双向追踪
        fwd = trace_streamline(sx, sy, 'forward')
        bwd = trace_streamline(sx, sy, 'backward')

        # 合并：反向（逆序）+ 正向
        bwd.reverse()
        all_pts = bwd + fwd[1:]  # 去掉重复的起点

        if len(all_pts) < 3:
            continue

        pts_arr = np.array(all_pts, dtype=np.float32)

        # 计算曲线长度
        diffs = np.diff(pts_arr, axis=0)
        curve_len = np.sum(np.sqrt(np.sum(diffs ** 2, axis=1)))
        if curve_len < min_len:
            continue

        # 检查是否与已追踪的曲线过于接近（去重）
        mid_idx = len(pts_arr) // 2
        mx, my = int(round(pts_arr[mid_idx, 0])), int(round(pts_arr[mid_idx, 1]))
        if 0 <= mx < w and 0 <= my < h and traced_mask[my, mx]:
            continue

        # 标记已追踪区域
        for px, py in pts_arr[::3]:
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < w and 0 <= iy < h:
                # 标记周围小范围
                rr = max(2, spacing // 4)
                y0, y1 = max(0, iy - rr), min(h, iy + rr + 1)
                x0, x1 = max(0, ix - rr), min(w, ix + rr + 1)
                traced_mask[y0:y1, x0:x1] = True

        # 简化曲线：每隔几步取一个点
        simplified = pts_arr[::max(1, int(step_size))].astype(np.int32)
        if len(simplified) >= 2:
            # 再用样条平滑
            if len(simplified) >= 4:
                try:
                    tck, u = splprep([simplified[:, 0].astype(float),
                                       simplified[:, 1].astype(float)],
                                      s=len(simplified) * 0.5, k=min(3, len(simplified) - 1))
                    u_new = np.linspace(0, 1, max(len(simplified), 30))
                    sx_new, sy_new = splev(u_new, tck)
                    simplified = np.vstack([sx_new, sy_new]).T.astype(np.int32)
                except Exception:
                    pass
            streamlines.append(simplified)

    return streamlines


def draw_segface_elements(canvas, mask, rng=None):
    """根据 SegFace 分割结果绘制头发、衣服、眼镜轮廓，并在空白区域加入短小平行线条"""
    if rng is None:
        rng = np.random.RandomState()

    # 眼镜（类别 15）—— 凌乱叠笔模拟手绘镜框
    glass_contours = extract_contours_from_mask(mask, 15)
    for cnt in glass_contours:
        if cv2.contourArea(cnt) > 100:
            pts = cnt.squeeze()
            if pts.ndim == 2 and len(pts) >= 4:
                # 平滑轮廓后用凌乱叠笔绘制
                smoothed = smooth_contour_points(cnt, num_points=50)
                normals = compute_curve_normals(smoothed, closed=False)
                n_total = len(smoothed)
                num_strokes = rng.randint(2, 3)
                for _ in range(num_strokes):
                    seg_frac = rng.uniform(0.5, 0.8)
                    start_frac = rng.uniform(0.0, max(0.001, 1.0 - seg_frac))
                    start_idx = int(start_frac * n_total)
                    end_idx = int((start_frac + seg_frac) * n_total)
                    end_idx = min(n_total, max(start_idx + 4, end_idx))
                    seg_pts = smoothed[start_idx:end_idx].astype(np.float32)
                    seg_normals = normals[start_idx:end_idx]
                    m = len(seg_pts)
                    if m < 2:
                        continue
                    offsets = _random_walk_offsets(m, 1.0, rng)
                    messy_pts = seg_pts + seg_normals * offsets[:, np.newaxis]
                    messy_pts = messy_pts.astype(np.int32)
                    cv2.polylines(canvas, [messy_pts], isClosed=False,
                                  color=(0, 0, 0), thickness=1)
            else:
                cv2.polylines(canvas, [cnt], isClosed=False,
                              color=(0, 0, 0), thickness=2)

    # 头发（类别 14）—— 外轮廓
    hair_contours = extract_contours_from_mask(mask, 14)
    for cnt in hair_contours:
        if cv2.contourArea(cnt) > 500:
            cv2.polylines(canvas, [cnt], isClosed=False, color=(0, 0, 0), thickness=2)

    # 头发内部：流线填充 —— 取子集 + 每段只画约10px，疏密有致
    hair_lines = generate_streamline_fill(
        mask, 14, spacing=10, step_size=2.5, max_steps=250,
        min_len=18, smooth_sigma=12, min_area=500)
    rng = np.random.RandomState(42)
    skip = max(1, len(hair_lines) // 35)  # 目标约35条
    seg_pts = 8  # 每段约 4×2.5=10px
    for i, pts in enumerate(hair_lines):
        if i % skip != 0:
            continue
        n = len(pts)
        if n <= seg_pts:
            segment = pts
        else:
            start_idx = rng.randint(0, n - seg_pts)
            segment = pts[start_idx:start_idx + seg_pts]
        if len(segment) >= 2:
            cv2.polylines(canvas, [segment], isClosed=False,
                          color=(50, 50, 50), thickness=2)

    # 脖子（类别 1）
    neck_contours = extract_contours_from_mask(mask, 1)
    for cnt in neck_contours:
        if cv2.contourArea(cnt) > 100:
            cv2.polylines(canvas, [cnt], isClosed=False, color=(0, 0, 0), thickness=2)

    # 耳朵（类别 4: 右耳, 5: 左耳）—— 从 SegFace 分割结果提取轮廓，闭合绘制
    for ear_class in [4, 5]:
        ear_contours = extract_contours_from_mask(mask, ear_class)
        for cnt in ear_contours:
            if cv2.contourArea(cnt) > 80:
                pts = cnt.squeeze()
                if pts.ndim == 2 and len(pts) >= 4:
                    # 先平滑轮廓确保闭合，再用凌乱叠笔绘制完整闭环
                    smoothed = smooth_contour_points(cnt, num_points=40)
                    # 确保首尾相接形成闭合
                    if not np.allclose(smoothed[0], smoothed[-1]):
                        smoothed = np.vstack([smoothed, smoothed[0]])
                    draw_messy_sketch_curve(canvas, smoothed, color=(0, 0, 0), thickness=1,
                                             closed=True, num_strokes=3, offset_std=0.8,
                                             segment_range=(0.55, 0.9), jitter_std=0.0, rng=rng)
                else:
                    cv2.polylines(canvas, [cnt], isClosed=True,
                                  color=(0, 0, 0), thickness=2)

    # 耳朵内部：流线填充 —— 与头发/衣服同理，沿耳廓方向绘制短曲线
    for ear_class in [4, 5]:
        ear_lines = generate_streamline_fill(
            mask, ear_class, spacing=6, step_size=2.0, max_steps=150,
            min_len=10, smooth_sigma=8, min_area=80)
        skip_e = max(1, len(ear_lines) // 6)  # 目标约6条
        seg_pts_ear = 5  # 每段约 5×2.0=10px
        for i, pts in enumerate(ear_lines):
            if i % skip_e != 0:
                continue
            n = len(pts)
            if n <= seg_pts_ear:
                segment = pts
            else:
                start_idx = rng.randint(0, n - seg_pts_ear)
                segment = pts[start_idx:start_idx + seg_pts_ear]
            if len(segment) >= 2:
                cv2.polylines(canvas, [segment], isClosed=False,
                              color=(50, 50, 50), thickness=2)

    # 衣领 / 衣服（类别 3）—— 外轮廓
    cloth_contours = extract_contours_from_mask(mask, 3)
    for cnt in cloth_contours:
        if cv2.contourArea(cnt) > 100:
            cv2.polylines(canvas, [cnt], isClosed=False, color=(0, 0, 0), thickness=2)

    # 衣服内部：流线填充 —— 取子集 + 每段只画约10px
    cloth_lines = generate_streamline_fill(
        mask, 3, spacing=18, step_size=2.5, max_steps=250,
        min_len=25, smooth_sigma=14, min_area=500)
    skip_c = max(1, len(cloth_lines) // 18)  # 目标约18条
    for i, pts in enumerate(cloth_lines):
        if i % skip_c != 0:
            continue
        n = len(pts)
        if n <= seg_pts:
            segment = pts
        else:
            start_idx = rng.randint(0, n - seg_pts)
            segment = pts[start_idx:start_idx + seg_pts]
        if len(segment) >= 2:
            cv2.polylines(canvas, [segment], isClosed=False,
                          color=(50, 50, 50), thickness=2)

def draw_face_sketch_from_image(img_bgr, use_segface=True):
    """
    输入 BGR 图像（numpy array），返回白底黑线的素描图（3通道 BGR）。
    若未检测到人脸，返回 None。
    参数 use_segface: 是否启用 SegFace 绘制头发和眼镜。
    """
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    detection_result = face_landmarker.detect(mp_image)
    if not detection_result.face_landmarks:
        return None

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    landmarks = detection_result.face_landmarks[0]  # list of NormalizedLandmark
    points = {}
    for idx, lm in enumerate(landmarks):
        x = int(lm.x * w)
        y = int(lm.y * h)
        points[idx] = (x, y)

    # 随机数生成器（固定种子可复现，去掉种子则每次不同）
    rng = np.random.RandomState(None)  # None = 每次随机

    # 脸型轮廓 —— 单笔绘制，下巴线条简洁
    for seg_indices in FACE_OVAL_SEGMENTS:
        seg_pts = [points[i] for i in seg_indices if i in points]
        if len(seg_pts) >= 2:
            draw_messy_sketch_curve(canvas, seg_pts, color=(0, 0, 0), thickness=1,
                                     closed=False, num_strokes=1, offset_std=0.0,
                                     segment_range=(0.8, 1.0), jitter_std=0.0, rng=rng)

    # 耳朵 —— 由 SegFace 分割结果绘制（见 draw_segface_elements）

    # 眉毛 —— 每边 2~3 笔重叠，笔触覆盖整条眉形的大部分
    left_brow_pts = [points[i] for i in [276, 283, 282, 295, 285] if i in points]
    right_brow_pts = [points[i] for i in [46, 53, 52, 65, 55] if i in points]
    draw_messy_sketch_brow(canvas, left_brow_pts, color=(0, 0, 0), thickness=1, rng=rng)
    draw_messy_sketch_brow(canvas, right_brow_pts, color=(0, 0, 0), thickness=1, rng=rng)

    # 眼睛外轮廓 —— 2 笔重叠勾勒
    left_eye_pts = [points[i] for i in LEFT_EYE_CONTOUR if i in points]
    draw_messy_sketch_curve(canvas, left_eye_pts, color=(0, 0, 0), thickness=1,
                             closed=True, num_strokes=2, offset_std=0.8,
                             segment_range=(0.55, 0.85), jitter_std=0.0, rng=rng)
    left_crease_pts = [points[i] for i in LEFT_EYELID_CREASE if i in points]
    if len(left_crease_pts) > 2:
        draw_messy_sketch_curve(canvas, left_crease_pts, color=(80, 80, 80), thickness=1,
                                 closed=False, num_strokes=2, offset_std=0.6,
                                 segment_range=(0.5, 0.8), jitter_std=0.0, rng=rng)

    right_eye_pts = [points[i] for i in RIGHT_EYE_CONTOUR if i in points]
    draw_messy_sketch_curve(canvas, right_eye_pts, color=(0, 0, 0), thickness=1,
                             closed=True, num_strokes=2, offset_std=0.8,
                             segment_range=(0.55, 0.85), jitter_std=0.0, rng=rng)
    right_crease_pts = [points[i] for i in RIGHT_EYELID_CREASE if i in points]
    if len(right_crease_pts) > 2:
        draw_messy_sketch_curve(canvas, right_crease_pts, color=(80, 80, 80), thickness=1,
                                 closed=False, num_strokes=2, offset_std=0.6,
                                 segment_range=(0.5, 0.8), jitter_std=0.0, rng=rng)

    # 虹膜与瞳孔 —— 2 段重叠圆弧
    left_iris = points.get(468)
    right_iris = points.get(473)
    if left_iris:
        eye_width = np.linalg.norm(np.array(points[33]) - np.array(points[133]))
        iris_radius = max(2, int(eye_width * 0.2))
        draw_messy_sketch_circle(canvas, left_iris, iris_radius, color=(0, 0, 0),
                                  thickness=1, num_strokes=2, offset_std=0.6, rng=rng)
        cv2.circle(canvas, left_iris, int(iris_radius * 0.6), (0, 0, 0), -1)
        cv2.circle(canvas, (left_iris[0] - 2, left_iris[1] - 2), 2, (255, 255, 255), -1)
    if right_iris:
        eye_width = np.linalg.norm(np.array(points[362]) - np.array(points[263]))
        iris_radius = max(2, int(eye_width * 0.2))
        draw_messy_sketch_circle(canvas, right_iris, iris_radius, color=(0, 0, 0),
                                  thickness=1, num_strokes=2, offset_std=0.6, rng=rng)
        cv2.circle(canvas, right_iris, int(iris_radius * 0.6), (0, 0, 0), -1)
        cv2.circle(canvas, (right_iris[0] - 2, right_iris[1] - 2), 2, (255, 255, 255), -1)

    # 鼻子 —— 2 笔重叠
    nose_loop_pts = [points[i] for i in NOSE_CUSTOM_LOOP if i in points]
    if len(nose_loop_pts) >= 3:
        draw_messy_sketch_curve(canvas, nose_loop_pts, color=(0, 0, 0), thickness=1,
                                 closed=True, num_strokes=2, offset_std=0.6,
                                 segment_range=(0.55, 0.9), jitter_std=0.0, rng=rng)

    # 嘴唇 —— 外唇 2~3 笔重叠，内唇 2 笔
    lip_outer_pts = [points[i] for i in LIP_OUTER if i in points]
    draw_messy_sketch_curve(canvas, lip_outer_pts, color=(0, 0, 0), thickness=1,
                             closed=True, num_strokes=3, offset_std=1.0,
                             segment_range=(0.5, 0.85), jitter_std=0.0, rng=rng)
    lip_inner_upper = [points[i] for i in LIP_INNER_UPPER if i in points]
    lip_inner_lower = [points[i] for i in LIP_INNER_LOWER if i in points]
    draw_messy_sketch_curve(canvas, lip_inner_upper, color=(0, 0, 0), thickness=1,
                             closed=False, num_strokes=2, offset_std=0.5,
                             segment_range=(0.55, 0.8), jitter_std=0.0, rng=rng)
    draw_messy_sketch_curve(canvas, lip_inner_lower, color=(0, 0, 0), thickness=1,
                             closed=False, num_strokes=2, offset_std=0.5,
                             segment_range=(0.55, 0.8), jitter_std=0.0, rng=rng)
    # if 0 in points and 13 in points and 17 in points:
    #     # 用三点样条代替直线，使唇缝跟随自然弧度
    #     mouth_line = [points[0], points[13], points[17]]
    #     draw_smooth_curve(canvas, mouth_line, color=(0, 0, 0), thickness=1, closed=False)

    # ---- 新增：使用 SegFace 绘制头发和眼镜 ----
    if use_segface:
        try:
            mask = get_segface_mask(img_bgr)
            draw_segface_elements(canvas, mask, rng=rng)
        except Exception as e:
            print(f"[警告] SegFace 绘制失败: {e}，将仅使用 MediaPipe 结果。")

    return canvas


def draw_face_sketch_advanced(image_path, output_path="sketch_advanced.jpg", use_segface=True):
    img = cv2.imread(image_path)
    if img is None:
        print("无法读取图像")
        return
    canvas = draw_face_sketch_from_image(img, use_segface=use_segface)
    if canvas is not None:
        cv2.imwrite(output_path, canvas)
        print(f"精细简笔画已保存至：{output_path}")
    else:
        print("未检测到人脸")


if __name__ == "__main__":
    draw_face_sketch_advanced("3.png", "3_out.png", use_segface=True)