"""
robotWriter 核心模块
提供共享的数据模型、机器人控制器、G-code 工具和配置。
"""

from .data_models import Point, Stroke, LogEntry
from .robot_controller import RobotController
from .gcode_utils import GCodeGenerator, GCodeParser
from .config import (
    RobotConfig, GCodeConfig, FacePipelineConfig,
    CalligraphyPipelineConfig, AppConfig, get_config
)

__all__ = [
    'Point', 'Stroke', 'LogEntry',
    'RobotController',
    'GCodeGenerator', 'GCodeParser',
    'RobotConfig', 'GCodeConfig', 'FacePipelineConfig',
    'CalligraphyPipelineConfig', 'AppConfig', 'get_config',
]
