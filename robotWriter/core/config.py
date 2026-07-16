"""
config.py — 统一配置管理

集中管理所有模块的配置参数。
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class GCodeConfig:
    """G-code 生成参数"""
    scale: float = 1.0                # 缩放比例
    origin_x: float = 0.0             # 原点 X 偏移 (mm)
    origin_y: float = 0.0             # 原点 Y 偏移 (mm)
    safe_z: float = 5.0               # 安全高度 (mm)
    surface_z: float = 0.0            # 表面深度 (mm)
    max_depth: float = -2.0           # 最大雕刻深度 (mm)
    feed_rate: int = 1000             # 默认进给速率 (mm/min)
    travel_feed: int = 3000           # 空行程进给速率 (mm/min)
    work_height: float = 0.0          # 工作高度偏移 (mm)
    base_size_mm: float = 100.0       # 基础尺寸


@dataclass
class RobotConfig:
    """机器人连接参数"""
    baud_rate: int = 115200
    connect_timeout: float = 10.0
    command_delay: float = 0.05       # 命令间延迟 (s)
    default_feedrate: int = 3000
    default_port: str = "/dev/ttyUSB0"


@dataclass
class FacePipelineConfig:
    """人脸转素描流水线参数"""
    machine_width: float = 100        # 机器工作宽度 (mm)
    machine_height: float = 100       # 机器工作高度 (mm)
    safe_z: float = 10                # 抬刀高度
    work_z: float = -2               # 工作平面 Z（负值=下压深度）
    feedrate: int = 1500              # 走刀速度
    plunge_rate: int = 1000           # 下刀速度
    min_contour_area: int = 2         # 最小轮廓面积
    simplify_epsilon: float = 0.005   # 轮廓简化精度
    sketch_method: str = "pencil"     # 素描方式: 'canny' | 'pencil'


@dataclass
class CalligraphyPipelineConfig:
    """书法流水线参数"""
    lstm_model: str = "new_train_phase_2"
    rl_model: Optional[str] = None    # RL 模型路径，None 则自动查找
    tool: str = "brush"               # 笔刷类型: brush | ellipse | marker
    alpha: float = 0.04               # 缩放因子
    use_z_variation: bool = True      # 是否启用 Z 变深
    inner_radius: float = 230.0       # 内半径（笔压映射）
    outer_radius: float = 380.0       # 外半径（笔压映射）
    auto_fit: bool = True             # 自动适配工作区域
    merge_threshold: float = 15.0     # 笔画合并距离阈值(mm), 增大合并更多笔画


@dataclass
class AppConfig:
    """应用全局配置"""
    # 基础路径
    write_root: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "write"
    ))
    facewrite_root: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "faceWrite"
    ))
    output_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"
    ))
    upload_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uploads"
    ))

    # Web 服务器
    host: str = "0.0.0.0"
    port: int = 8080
    debug: bool = False

    # 子配置
    gcode: GCodeConfig = field(default_factory=GCodeConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    face: FacePipelineConfig = field(default_factory=FacePipelineConfig)
    calligraphy: CalligraphyPipelineConfig = field(default_factory=CalligraphyPipelineConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        """保存配置到 JSON 文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "AppConfig":
        """从 JSON 文件加载配置"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        config = cls()
        for key in ['host', 'port', 'debug', 'output_dir', 'upload_dir',
                     'write_root', 'facewrite_root']:
            if key in data:
                setattr(config, key, data[key])

        if 'gcode' in data:
            for k, v in data['gcode'].items():
                if hasattr(config.gcode, k):
                    setattr(config.gcode, k, v)

        if 'robot' in data:
            for k, v in data['robot'].items():
                if hasattr(config.robot, k):
                    setattr(config.robot, k, v)

        if 'face' in data:
            for k, v in data['face'].items():
                if hasattr(config.face, k):
                    setattr(config.face, k, v)

        if 'calligraphy' in data:
            for k, v in data['calligraphy'].items():
                if hasattr(config.calligraphy, k):
                    setattr(config.calligraphy, k, v)

        return config


# 全局单例
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取全局配置单例"""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def set_config(config: AppConfig):
    """设置全局配置"""
    global _config
    _config = config
