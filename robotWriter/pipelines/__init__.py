"""
pipelines/__init__.py — 流水线模块

三条主要流水线：
- face_pipeline: 人脸照片 → 素描 → G-code
- calligraphy_pipeline: 书法图片 → LSTM+RL → G-code
- handwriting_pipeline: 手写板实时采集 → G-code
"""

from pipelines.face_pipeline import FacePipeline
from pipelines.calligraphy_pipeline import CalligraphyPipeline
from pipelines.handwriting_pipeline import HandwritingPipeline

__all__ = ['FacePipeline', 'CalligraphyPipeline', 'HandwritingPipeline']
