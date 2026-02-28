"""
Liveness Detection System
Production-ready face liveness detection with anti-spoofing
"""

__version__ = "1.0.0"
__author__ = "Liveness Detection Team"

from .config.config import (
    SystemConfig,
    RuleBasedConfig,
    CNNAntiSpoofConfig,
    FusionConfig,
    get_default_config,
    get_training_config,
    get_inference_config
)

__all__ = [
    'SystemConfig',
    'RuleBasedConfig',
    'CNNAntiSpoofConfig',
    'FusionConfig',
    'get_default_config',
    'get_training_config',
    'get_inference_config',
]
