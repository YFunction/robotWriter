"""
calligraphy_pipeline.py — 书法图片转 G-code 流水线

封装 write 项目的完整处理流程（5 步）：
1. 图片预处理（任意尺寸 → 256×256 PNG）
2. LSTM 粗轨迹提取 (seq_extract/test.py)
3. npz → npy 坐标转换
4. RL SAC 笔触精调 (rl_finetune/infer_rl.py)
5. 生成 G-code (rl_finetune/rl_to_gcode.py)

使用 write/.venv 中的 Python 环境运行子进程。
"""

import os
import sys
import math
import shutil
import subprocess
import tempfile
from typing import Optional, Dict, Any

import numpy as np
from PIL import Image

from core.config import CalligraphyPipelineConfig, get_config
from core.data_models import PipelineResult


class CalligraphyPipeline:
    """书法图片 → LSTM + RL → G-code 流水线"""

    def __init__(self, config: CalligraphyPipelineConfig = None):
        self.config = config or get_config().calligraphy
        self.app_config = get_config()

        # 路径设置
        self.write_root = os.path.abspath(self.app_config.write_root)
        self.venv_python = os.path.join(self.write_root, '.venv', 'bin', 'python')
        self.seq_extract_dir = os.path.join(self.write_root, 'seq_extract')

        # ── 字体→LSTM模型 + RL模型映射 ──
        # key: 字体文件名（支持带/不带扩展名）
        # LSTM 模型名（seq_extract 中的 TensorFlow checkpoint 名）
        self.font_lstm_map = {
            "楷书.TTF": "new_train_phase_2",
            "楷书":     "new_train_phase_2",
            "草书.ttf": "caoshu",
            "草书":     "caoshu",
        }
        # RL 模型路径（PyTorch .pth），统一指向官方 30000 步模型
        _rl_default = os.path.join(
            self.write_root, 'rl_finetune', 'result', 'models', 'demo',
            'checkpoint_epoch3.pth'
        )
        self.font_rl_map = {
            "楷书.TTF": _rl_default,
            "楷书":     _rl_default,
            "草书.ttf": _rl_default,
            "草书":     _rl_default,
        }

        # 检查环境
        self._check_env()

    def _check_env(self):
        """检查必要的环境和路径"""
        if not os.path.exists(self.venv_python):
            print(f"[CalligraphyPipeline] 警告: .venv Python 不存在: {self.venv_python}")
        if not os.path.exists(self.seq_extract_dir):
            print(f"[CalligraphyPipeline] 警告: seq_extract 目录不存在: {self.seq_extract_dir}")

    @property
    def is_available(self) -> bool:
        """检查流水线是否可用"""
        return os.path.exists(self.venv_python) and os.path.exists(self.seq_extract_dir)

    def _run_venv(self, cmd: str, cwd: str = None) -> subprocess.CompletedProcess:
        """在 .venv 中运行命令"""
        if cwd is None:
            cwd = self.write_root
        full_cmd = f'{self.venv_python} {cmd}'
        return subprocess.run(
            full_cmd, shell=True, cwd=cwd,
            capture_output=True, text=True,
            encoding='utf-8', errors='replace'
        )

    def step1_preprocess(self, image_path: str, work_dir: str) -> str:
        """
        [1/5] 预处理：任意图片 → 256×256 PNG（白底居中）
        """
        os.makedirs(work_dir, exist_ok=True)
        img = Image.open(image_path).convert('RGB')
        w, h = img.size
        size = max(w, h)

        canvas = Image.new('RGB', (size, size), (255, 255, 255))
        canvas.paste(img, ((size - w) // 2, (size - h) // 2))
        canvas = canvas.resize((256, 256), Image.LANCZOS)

        png_path = os.path.join(work_dir, 'input.png')
        canvas.save(png_path, 'PNG')
        return png_path

    def step2_lstm_inference(self, work_dir: str, model_name: str = None) -> str:
        """
        [2/5] LSTM 粗轨迹提取
        
        Args:
            work_dir:   包含 input.png 的工作目录
            model_name: LSTM模型名（如 "new_train_phase_2" 或 "caoshu"），None 用配置默认值
        """
        _model = model_name or self.config.lstm_model
        cmd = f'test.py --input {work_dir} --model {_model}'
        result = self._run_venv(cmd, cwd=self.seq_extract_dir)

        # 查找输出 npz
        npz_candidates = []
        tools_dir = os.path.join(self.seq_extract_dir, 'tools')
        if os.path.isdir(tools_dir):
            npz_candidates = sorted(
                [f for f in os.listdir(tools_dir) if f.endswith('.npz')],
                key=lambda x: os.path.getmtime(os.path.join(tools_dir, x)),
                reverse=True
            )

        for npz_file in npz_candidates:
            return os.path.join(tools_dir, npz_file)

        raise RuntimeError(f'LSTM 推理失败，未找到输出 npz: {result.stderr}')

    def step3_npz_to_npy(self, npz_path: str, work_dir: str) -> str:
        """
        [3/5] npz → npy 坐标转换
        """
        # 确保 Callienv 在 sys.path 中（skel_utils 所在目录）
        callienv_envs = os.path.join(self.write_root, 'rl_finetune', 'Callienv', 'envs')
        if callienv_envs not in sys.path:
            sys.path.insert(0, callienv_envs)

        try:
            import skel_utils
        except ImportError:
            raise ImportError("需要 skel_utils 模块，请确保 write/rl_finetune/Callienv/envs 目录存在")

        temp_dir = os.path.join(work_dir, 'temp_data')
        os.makedirs(temp_dir, exist_ok=True)

        # 复制输入图片
        png_src = os.path.join(work_dir, 'input.png')
        png_dst = os.path.join(temp_dir, '0.png')
        if os.path.exists(png_src):
            shutil.copy(png_src, png_dst)

        # 加载 npz 并转换
        d = np.load(npz_path, allow_pickle=True)
        gp = skel_utils.make_global_nplist(
            d['strokes_data'], d['init_cursors'],
            int(d['image_size']), list(d['round_length']),
            cursor_type='next', min_window_size=32, raster_size=128
        )
        arr = np.array(gp)
        scale = 256 / int(d['image_size'])
        arr[:, 1:] *= scale

        npy_path = os.path.join(temp_dir, '0.npy')
        np.save(npy_path, arr)
        return npy_path

    def _find_rl_model(self, font_filename: str = None) -> str:
        """根据字体文件名查找对应的 RL 模型路径。
        
        Args:
            font_filename: 字体文件名（如 "草书.ttf"），None 则自动搜索最新
        
        Returns:
            RL 模型 .pth 完整路径
        """
        # 1. 查映射表
        if font_filename:
            for key, path in self.font_rl_map.items():
                if key.lower() == font_filename.lower():
                    if path and os.path.exists(path):
                        return path
                    break  # 找到 key 但 path=None，走自动搜索
        
        # 2. 自动搜索：优先找官方 30000 步模型 (checkpoint_epoch3)，否则取最新
        result_dir = os.path.join(self.write_root, 'rl_finetune', 'result')
        if os.path.isdir(result_dir):
            # 优先匹配 checkpoint_epoch3.pth（官方 30000 步模型）
            official = os.path.join(result_dir, 'models', 'demo', 'checkpoint_epoch3.pth')
            if os.path.exists(official):
                return official
            # 否则取最新
            candidates = []
            for root, dirs, files in os.walk(result_dir):
                for f in files:
                    if f.endswith('.pth'):
                        full = os.path.join(root, f)
                        candidates.append((os.path.getmtime(full), full))
            if candidates:
                candidates.sort(reverse=True)
                return candidates[0][1]
        
        raise RuntimeError(f'RL 模型未找到（字体: {font_filename}）')

    def step4_rl_inference(self, work_dir: str, model_path: str = None) -> str:
        """
        [4/5] RL SAC 笔触精调
        
        Args:
            work_dir:   工作目录
            model_path: RL模型路径，None 则自动搜索
        """
        temp_dir = os.path.join(work_dir, 'temp_data')
        tool_prop = os.path.join(
            self.write_root, 'rl_finetune', 'tool_property',
            f'{self.config.tool}.json'
        )

        if not model_path:
            # 自动查找 RL 模型（递归搜索子目录）
            result_dir = os.path.join(self.write_root, 'rl_finetune', 'result')
            if os.path.isdir(result_dir):
                candidates = []
                for root, dirs, files in os.walk(result_dir):
                    for f in files:
                        if f.endswith('.pth'):
                            full = os.path.join(root, f)
                            candidates.append((os.path.getmtime(full), full))
                if candidates:
                    candidates.sort(reverse=True)
                    model_path = candidates[0][1]

        if not model_path or not os.path.exists(model_path):
            raise RuntimeError(f'RL 模型未找到: {model_path}')

        cmd = (
            f'rl_finetune/infer_rl.py '
            f'--model {model_path} '
            f'--image {temp_dir}/0.png '
            f'--skel {temp_dir}/0.npy '
            f'--tool {self.config.tool} '
            f'--tool-property {tool_prop} '
            f'--output {work_dir}/'
        )
        result = self._run_venv(cmd)

        # 查找精调输出
        for f in sorted(os.listdir(work_dir), reverse=True):
            if f.endswith('_refined.npz'):
                return os.path.join(work_dir, f)

        raise RuntimeError(f'RL 推理失败: {result.stderr}')

    def step5_generate_gcode(self, refined_path: str, output_path: str,
                              offset_x: float = 0.0, offset_y: float = 0.0,
                              alpha: float = None,
                              inner_radius: float = None,
                              outer_radius: float = None,
                              merge_threshold: float = None) -> str:
        """
        [5/5] 生成 G-code（支持逐字偏移和缩放）

        Args:
            refined_path:  RL 精调输出 npz 路径
            output_path:   输出 gcode 路径
            offset_x:      X 方向偏移 (mm)
            offset_y:      Y 方向偏移 (mm)
            alpha:         笔画缩放因子，None 则用配置默认值
            inner_radius:  工作区域内半径，None 则用配置默认值
            outer_radius:  工作区域外半径，None 则用配置默认值
            merge_threshold: 笔画合并距离阈值
        """
        _alpha = alpha if alpha is not None else self.config.alpha
        _inner = inner_radius if inner_radius is not None else self.config.inner_radius
        _outer = outer_radius if outer_radius is not None else self.config.outer_radius
        _merge = merge_threshold if merge_threshold is not None else self.config.merge_threshold
        z_flag = '--use-z-variation' if self.config.use_z_variation else ''

        cmd = (
            f'rl_finetune/rl_to_gcode.py '
            f'--input {refined_path} '
            f'--output {output_path} '
            f'--alpha {_alpha} '
            f'--offset-x {offset_x} '
            f'--offset-y {offset_y} '
            f'--merge-threshold {_merge} '
            f'--inner-radius {_inner} '
            f'--outer-radius {_outer} '
            f'{z_flag}'
        )
        result = self._run_venv(cmd)

        if os.path.exists(output_path):
            return output_path
        raise RuntimeError(f'GCode 生成失败: {result.stderr}')

    def run_full_pipeline(self, image_path: str,
                           output_dir: str = None) -> PipelineResult:
        """
        一键运行完整流水线：图片 → G-code

        Args:
            image_path: 输入图片路径
            output_dir: 输出目录，默认使用临时目录

        Returns:
            PipelineResult 包含 G-code 文本
        """
        result = PipelineResult(success=False, message="")

        if not self.is_available:
            result.message = "书法流水线不可用：缺少 .venv 环境或 seq_extract 模块"
            return result

        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix='calli_')

        work_dir = os.path.join(output_dir, 'work')
        os.makedirs(work_dir, exist_ok=True)

        try:
            # Step 1: 预处理
            result.message = "[1/5] 图片预处理..."
            png_path = self.step1_preprocess(image_path, work_dir)

            # Step 2: LSTM 粗提取
            result.message = "[2/5] LSTM 粗轨迹提取..."
            npz_path = self.step2_lstm_inference(work_dir)

            # Step 3: 坐标转换
            result.message = "[3/5] 坐标转换..."
            npy_path = self.step3_npz_to_npy(npz_path, work_dir)

            # Step 4: RL 精调
            result.message = "[4/5] RL SAC 笔触精调..."
            refined_path = self.step4_rl_inference(work_dir)

            # Step 5: G-code 生成
            result.message = "[5/5] G-code 生成..."
            gcode_path = os.path.join(output_dir, 'output.gcode')
            self.step5_generate_gcode(refined_path, gcode_path)

            # 读取结果
            with open(gcode_path, 'r', encoding='utf-8') as f:
                result.gcode = f.read()

            # 预览图（输入图）
            with open(png_path, 'rb') as f:
                result.preview_image = f.read()

            result.success = True
            result.message = f"流水线完成！G-code: {len(result.gcode)} 字符"

        except Exception as e:
            result.message = f"流水线执行失败: {str(e)}"
            result.error = str(e)

        return result

    # ═══════════════════════════════════════════════════════
    #  多字书法管线（逐字 LSTM+RL → 扇形排版 GCode）
    # ═══════════════════════════════════════════════════════

    def run_multi_char(self, text: str, font_path: str,
                        output_dir: str = None,
                        params: dict = None,
                        progress_cb = None) -> PipelineResult:
        """多汉字书法 GCode 生成（串行逐字，LSTM → RL → GCode）。

        progress_cb: fn(stage_str, current_int, total_int, message_str)
        """
        from PIL import Image, ImageDraw, ImageFont
        from datetime import datetime

        result = PipelineResult(success=False, message="")

        if not self.is_available:
            result.message = "书法流水线不可用"
            return result

        params = params or {}
        base_alpha = params.get("alpha", self.config.alpha)
        inner_r = params.get("inner_radius", self.config.inner_radius)
        outer_r = params.get("outer_radius", self.config.outer_radius)

        chars = list(text)
        N = len(chars)
        if N == 0:
            result.message = "文字为空"
            return result

        def _prog(stage, cur, tot, msg):
            if progress_cb:
                try: progress_cb(stage, cur, tot, msg)
                except: pass

        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix='mc_')

        # ── 根据字体选择 LSTM + RL 模型 ──
        font_basename = os.path.basename(font_path)
        lstm_model = self.font_lstm_map.get(font_basename, self.config.lstm_model)
        name_no_ext = os.path.splitext(font_basename)[0]
        if lstm_model == self.config.lstm_model:
            lstm_model = self.font_lstm_map.get(name_no_ext, self.config.lstm_model)
        rl_model_path = self._find_rl_model(font_basename)
        print(f"[run_multi_char] font={font_basename} lstm={lstm_model} rl={rl_model_path}", flush=True)

        # ═══════════════ Phase 1: 逐字渲染 256×256 ═══════════════
        _prog("render", 0, N, f"渲染 {N} 个字…")
        try:
            base_font = ImageFont.truetype(font_path, size=200)
        except Exception as e:
            result.message = f"字体加载失败: {e}"
            return result

        char_png_paths = []
        for i, ch in enumerate(chars):
            img = Image.new("RGB", (256, 256), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=base_font)
            cw, ch_px = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if max(cw, ch_px) > 0:
                fs = max(12, min(int(200 * (256 * 0.82) / max(cw, ch_px)), 300))
                f = ImageFont.truetype(font_path, size=fs)
                bbox = draw.textbbox((0, 0), ch, font=f)
            else:
                f = base_font
            draw.text(((256 - (bbox[2]-bbox[0]))/2 - bbox[0],
                       (256 - (bbox[3]-bbox[1]))/2 - bbox[1]),
                      ch, font=f, fill=(0, 0, 0))
            p = os.path.join(output_dir, f'char_{i}.png')
            img.save(p, 'PNG')
            char_png_paths.append(p)
        _prog("render", N, N, "渲染完成")

        # ═══════════════ Phase 2: 扇形布局计算 ═══════════════
        mid_r = (inner_r + outer_r) / 2
        usable_w = 2 * math.sqrt(max(0, outer_r**2 - mid_r**2)) * 0.90
        char_w_mm = usable_w / (N + (N - 1) * 0.15)
        char_h_mm = (outer_r - inner_r) * 0.80
        char_mm = min(char_w_mm, char_h_mm)
        spacing = char_mm * 0.15
        total_w = N * char_mm + (N - 1) * spacing
        start_x = -total_w / 2
        base_y = mid_r - char_mm / 2
        char_alpha = base_alpha * (char_mm / 100.0)

        # ═══════════════ Phase 3: 逐字 LSTM+RL+偏移GCode ═══════════════
        gcode_parts = []
        gcode_parts.append(f"; ========================================")
        gcode_parts.append(f"; robotWriter 多字书法 G-code (LSTM+RL)")
        gcode_parts.append(f"; 文字: {text}")
        gcode_parts.append(f"; 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        gcode_parts.append(f"; 扇形区域: R_in={inner_r} R_out={outer_r} mm")
        gcode_parts.append(f"; 字高: {char_mm:.1f}mm | 字数: {N}")
        gcode_parts.append(f"; ========================================")

        for i, (ch, png_path) in enumerate(zip(chars, char_png_paths)):
            wd = os.path.join(output_dir, f'char_{i}')
            os.makedirs(wd, exist_ok=True)

            # Step 2: LSTM
            _prog("lstm", i+1, N, f"「{ch}」LSTM 轨迹提取…")
            try:
                shutil.copy(png_path, os.path.join(wd, 'input.png'))
                npz_path = self.step2_lstm_inference(wd, model_name=lstm_model)
            except Exception as e:
                result.message = f"字「{ch}」LSTM 失败: {e}"
                return result

            # Step 3: npz→npy
            _prog("npz2npy", i+1, N, f"「{ch}」坐标转换…")
            try:
                self.step3_npz_to_npy(npz_path, wd)
            except Exception as e:
                result.message = f"字「{ch}」坐标转换失败: {e}"
                return result

            # Step 4: RL
            _prog("rl", i+1, N, f"「{ch}」RL 笔触精调…")
            try:
                refined_path = self.step4_rl_inference(wd, model_path=rl_model_path)
            except Exception as e:
                result.message = f"字「{ch}」RL 失败: {e}"
                return result

            # Step 5: GCode
            _prog("gcode", i+1, N, f"「{ch}」生成 GCode…")
            ox = start_x + i * (char_mm + spacing)
            oy = base_y
            out_path = os.path.join(wd, f'char_{i}.gcode')
            try:
                self.step5_generate_gcode(
                    refined_path, out_path,
                    offset_x=ox/1000.0, offset_y=oy/1000.0,
                    alpha=char_alpha,
                    inner_radius=inner_r, outer_radius=outer_r
                )
            except Exception as e:
                result.message = f"字「{ch}」GCode 失败: {e}"
                return result

            if os.path.exists(out_path):
                with open(out_path, 'r', encoding='utf-8') as f:
                    seg = f.read()
                gcode_parts.append(f"; --- 字[{i+1}]: 「{ch}」 offset=({ox:.1f},{oy:.1f})mm ---")
                for line in seg.split('\n'):
                    s = line.strip()
                    if s.startswith(('G0', 'G1', 'G21', 'G90')):
                        gcode_parts.append(s)

        result.success = True
        result.gcode = '\n'.join(gcode_parts)
        result.message = f"「{text}」{N} 字书法 G-code 生成成功（LSTM+RL），字高 {char_mm:.1f}mm"
        return result
