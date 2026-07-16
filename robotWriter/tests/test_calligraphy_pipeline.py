"""
test_calligraphy_pipeline.py — 书法流水线测试

测试 CalligraphyPipeline:
- 环境检测
- 图片预处理
- 字体→模型映射
- 子进程调用 (mock)
- 多字处理
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock, mock_open

PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from core.config import CalligraphyPipelineConfig
from core.data_models import PipelineResult

try:
    from pipelines.calligraphy_pipeline import CalligraphyPipeline
    HAS_CALLI_PIPELINE = True
except ImportError as e:
    HAS_CALLI_PIPELINE = False
    IMPORT_ERROR = str(e)


@pytest.fixture
def pipeline():
    """创建 CalligraphyPipeline 实例（mock 环境）"""
    if not HAS_CALLI_PIPELINE:
        pytest.skip(f"CalligraphyPipeline 不可用: {IMPORT_ERROR}")

    with patch.object(CalligraphyPipeline, '_check_env', return_value=None):
        # Mock venv_python 存在
        with patch.object(os.path, 'exists', return_value=True):
            config = CalligraphyPipelineConfig()
            p = CalligraphyPipeline(config=config)
            # 确保 mock 值正确
            p.venv_python = "/fake/path/.venv/bin/python"
            p.seq_extract_dir = "/fake/path/seq_extract"
            return p


# ═══════════════════════════════════════════════════════
#  可用性
# ═══════════════════════════════════════════════════════

class TestAvailability:
    def test_is_available_true_when_paths_exist(self, pipeline):
        """路径存在时 is_available 返回 True"""
        # is_available 内部检查 os.path.exists
        with patch.object(os.path, 'exists', return_value=True):
            assert pipeline.is_available is True

    def test_is_available_false_when_venv_missing(self):
        """venv 不存在时 is_available 返回 False"""
        with patch.object(CalligraphyPipeline, '_check_env', return_value=None):
            def path_exists(p):
                # 让 venv 和 seq_extract 都不存在
                return False
            with patch.object(os.path, 'exists', side_effect=path_exists):
                p = CalligraphyPipeline()
                assert not p.is_available

    def test_config_present(self, pipeline):
        assert pipeline.config is not None
        assert isinstance(pipeline.config, CalligraphyPipelineConfig)


# ═══════════════════════════════════════════════════════
#  Step 1: 图片预处理
# ═══════════════════════════════════════════════════════

class TestPreprocessing:
    def test_step1_output_path(self, pipeline, tmp_path):
        """预处理产生正确的输出路径"""
        # 创建测试图片
        from PIL import Image
        test_img = tmp_path / "test_input.png"
        img = Image.new('RGB', (200, 100), (0, 0, 0))
        img.save(str(test_img))

        work_dir = str(tmp_path / "work")
        output = pipeline.step1_preprocess(str(test_img), work_dir)
        assert output.endswith('input.png')
        assert os.path.exists(output)

        # 检查输出尺寸
        out_img = Image.open(output)
        assert out_img.size == (256, 256)

    def test_step1_landscape(self, pipeline, tmp_path):
        """横向图片 → 256×256"""
        from PIL import Image
        test_img = tmp_path / "landscape.png"
        img = Image.new('RGB', (400, 100), (255, 0, 0))
        img.save(str(test_img))

        output = pipeline.step1_preprocess(str(test_img), str(tmp_path / "work"))
        out_img = Image.open(output)
        assert out_img.size == (256, 256)

    def test_step1_portrait(self, pipeline, tmp_path):
        """纵向图片 → 256×256"""
        from PIL import Image
        test_img = tmp_path / "portrait.png"
        img = Image.new('RGB', (100, 400), (0, 255, 0))
        img.save(str(test_img))

        output = pipeline.step1_preprocess(str(test_img), str(tmp_path / "work"))
        out_img = Image.open(output)
        assert out_img.size == (256, 256)

    def test_step1_small_image(self, pipeline, tmp_path):
        """极小图片 → 256×256（会被放大）"""
        from PIL import Image
        test_img = tmp_path / "tiny.png"
        img = Image.new('RGB', (10, 10), (128, 128, 128))
        img.save(str(test_img))

        output = pipeline.step1_preprocess(str(test_img), str(tmp_path / "work"))
        out_img = Image.open(output)
        assert out_img.size == (256, 256)

    def test_step1_grayscale(self, pipeline, tmp_path):
        """灰度图 → 转为 RGB 再处理"""
        from PIL import Image
        test_img = tmp_path / "gray.png"
        img = Image.new('L', (100, 100), 128)
        img.save(str(test_img))

        output = pipeline.step1_preprocess(str(test_img), str(tmp_path / "work"))
        out_img = Image.open(output)
        assert out_img.mode == 'RGB'

    def test_step1_rgba(self, pipeline, tmp_path):
        """RGBA 图 → 处理"""
        from PIL import Image
        test_img = tmp_path / "rgba.png"
        img = Image.new('RGBA', (100, 100), (255, 255, 255, 128))
        img.save(str(test_img))

        output = pipeline.step1_preprocess(str(test_img), str(tmp_path / "work"))
        out_img = Image.open(output)
        assert out_img.size == (256, 256)


# ═══════════════════════════════════════════════════════
#  字体→模型映射
# ═══════════════════════════════════════════════════════

class TestFontMapping:
    def test_font_lstm_map_has_entries(self, pipeline):
        """字体映射表非空"""
        assert len(pipeline.font_lstm_map) > 0

    def test_kaishu_mapped(self, pipeline):
        """楷书有映射"""
        assert "楷书" in pipeline.font_lstm_map or "楷书.TTF" in pipeline.font_lstm_map

    def test_caoshu_mapped(self, pipeline):
        """草书有映射"""
        assert "草书" in pipeline.font_lstm_map or "草书.ttf" in pipeline.font_lstm_map

    def test_find_rl_model_auto(self, pipeline):
        """自动搜索 RL 模型"""
        with patch.object(os.path, 'isdir', return_value=True):
            with patch('os.walk') as mock_walk:
                mock_walk.return_value = [
                    ("/fake/rl_finetune/result", [], ["model_100.pth", "model_200.pth"]),
                ]
                with patch.object(os.path, 'getmtime', side_effect=[100, 200]):
                    path = pipeline._find_rl_model()
                    assert path.endswith('model_200.pth')  # 最新的

    def test_find_rl_model_no_models(self, pipeline):
        """无模型文件 → RuntimeError"""
        with patch.object(os.path, 'isdir', return_value=True):
            with patch('os.walk') as mock_walk:
                mock_walk.return_value = []
                with pytest.raises(RuntimeError, match="RL 模型未找到"):
                    pipeline._find_rl_model()


# ═══════════════════════════════════════════════════════
#  子进程调用 (mock)
# ═══════════════════════════════════════════════════════

class TestSubprocessCalls:
    def test_run_venv_format(self, pipeline):
        """_run_venv 命令格式"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            pipeline._run_venv("test.py --arg")
            call_args = mock_run.call_args[0][0]
            assert pipeline.venv_python in call_args
            assert "test.py" in call_args

    def test_run_venv_shell_true(self, pipeline):
        """使用 shell=True（已知风险）"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            pipeline._run_venv("test.py")
            assert mock_run.call_args[1].get('shell') is True

    def test_step2_lstm_inference_mock(self, pipeline, tmp_path):
        """LSTM 推理 — mock 子进程和文件系统"""
        work_dir = str(tmp_path)
        # 创建 input.png
        from PIL import Image
        img = Image.new('RGB', (256, 256), (0, 0, 0))
        img.save(os.path.join(work_dir, 'input.png'))

        # Mock subprocess
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            # Mock tools dir 有 npz
            tools_dir = os.path.join(pipeline.seq_extract_dir, 'tools')
            with patch.object(os.path, 'isdir', return_value=True):
                with patch('os.listdir') as mock_listdir:
                    mock_listdir.return_value = ['input.npz', 'other.npz']
                    with patch.object(os.path, 'getmtime', return_value=1000):
                        result = pipeline.step2_lstm_inference(work_dir)
                        assert result.endswith('.npz')
