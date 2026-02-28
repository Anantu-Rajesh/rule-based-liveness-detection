"""
Configuration file for Liveness Detection System
Production-ready configuration management
"""

from dataclasses import dataclass
from typing import Tuple, List
import os


@dataclass
class RuleBasedConfig:
    """Configuration for rule-based active liveness detection"""
    
    # MediaPipe Face Mesh settings
    max_num_faces: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.7
    refine_landmarks: bool = True
    
    # EAR (Eye Aspect Ratio) thresholds - ADJUSTED FOR BETTER DETECTION
    ear_blink_threshold: float = 0.25  # Increased from 0.21 (easier to detect)
    ear_consec_frames: int = 2
    ear_min_blinks: int = 1
    ear_max_blinks: int = 3
    
    # MAR (Mouth Aspect Ratio) thresholds - ADJUSTED FOR BETTER DETECTION
    # With simplified MAR formula: vertical/horizontal
    # Neutral mouth: 0.15-0.25, Smile: 0.35-0.60
    mar_smile_threshold: float = 0.25  # Very low threshold for easier detection
    mar_consec_frames: int = 3  # Reduced from 5 (faster detection)
    
    # Head pose thresholds (degrees) - ADJUSTED FOR BETTER DETECTION
    head_yaw_threshold: float = 15.0  # Reduced from 20.0 (don't need to turn as far)
    head_pitch_threshold: float = 12.0  # Reduced from 15.0 (don't need to tilt as far)
    head_roll_threshold: float = 15.0
    head_consec_frames: int = 5  # Reduced from 10 (don't need to hold as long)
    
    # Challenge settings - ADJUSTED FOR BETTER USER EXPERIENCE
    challenge_timeout: float = 10.0  # Increased from 8.0 (more time per challenge)
    total_timeout: float = 40.0  # Increased from 30.0 (more total time)
    min_challenges: int = 3  # Always require 3 challenges
    max_challenges: int = 3
    
    # Video settings
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30
    
    # Detection settings
    face_size_min: Tuple[int, int] = (100, 100)
    face_crop_margin: float = 0.2
    
    # Confidence scoring
    confidence_weights: dict = None
    
    def __post_init__(self):
        if self.confidence_weights is None:
            self.confidence_weights = {
                'blink': 0.35,
                'smile': 0.25,
                'head_turn': 0.40
            }


@dataclass
class CNNAntiSpoofConfig:
    """Configuration for CNN-based anti-spoofing"""
    
    # Model architecture
    model_name: str = 'efficientnet-b0'
    num_classes: int = 2  # live vs spoof
    input_size: Tuple[int, int] = (224, 224)
    pretrained: bool = True
    
    # Training hyperparameters
    batch_size: int = 64  # Increased for RTX 4060 (16GB VRAM)
    num_epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    lr_schedule: str = 'cosine'  # 'cosine' or 'step'
    use_mixed_precision: bool = True  # FP16 for faster training
    
    # Data augmentation
    use_augmentation: bool = True
    augmentation_strength: str = 'medium'  # 'light', 'medium', 'strong'
    
    # Training settings
    early_stopping_patience: int = 10
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5
    val_split: float = 0.2
    use_class_weights: bool = True  # Balance 14:1 spoof:real imbalance in LCC-FASD
    live_class_weight: float = 2.5  # Weight for minority class (real faces) - very gentle nudge
    
    # Inference settings
    confidence_threshold: float = 0.30  # Very low threshold due to class imbalance causing false rejections
    tta_enabled: bool = False  # Test-Time Augmentation
    ensemble_models: int = 1
    
    # Dataset paths
    dataset_root: str = './data/datasets'
    lcc_fasd_path: str = './data/datasets/LCC_FASD'  # LCC-FASD webcam-friendly dataset
    replay_attack_path: str = './data/datasets/Replay-Attack'
    
    # Model paths
    model_save_dir: str = './data/models'
    checkpoint_dir: str = './data/checkpoints'
    best_model_name: str = 'best_model.pth'
    
    # Device settings
    device: str = 'cuda'  # 'cuda' or 'cpu'
    num_workers: int = 8  # Increased for faster data loading
    pin_memory: bool = True  # Faster GPU transfer


@dataclass
class FusionConfig:
    """Configuration for decision fusion engine"""
    
    # Fusion strategy
    fusion_mode: str = 'weighted'  # Use weighted for better webcam compatibility
    
    # Thresholds - ADJUSTED FOR CLASS IMBALANCE IN LCC-FASD
    rule_based_min_confidence: float = 0.65  # Reduced from 0.75 (easier to pass)
    cnn_min_confidence: float = 0.30  # Very low - CNN has 53.82% BPCER (false rejection)
    
    # Weighted fusion (if fusion_mode == 'weighted')
    rule_based_weight: float = 0.85  # Very high weight - rule-based works well on webcam
    cnn_weight: float = 0.15  # Very low weight - CNN biased toward spoof detection
    combined_threshold: float = 0.58  # Lower threshold for safety margin on real faces
    
    # Cascade settings (if fusion_mode == 'cascade')
    cascade_order: List[str] = None
    fail_fast: bool = True
    
    def __post_init__(self):
        if self.cascade_order is None:
            self.cascade_order = ['rule_based', 'cnn']


@dataclass
class SystemConfig:
    """Main system configuration"""
    
    # Component configs
    rule_based: RuleBasedConfig = None
    cnn_antispoof: CNNAntiSpoofConfig = None
    fusion: FusionConfig = None
    
    # System settings
    use_rule_based: bool = True
    use_cnn_antispoof: bool = True
    verbose: bool = True
    save_logs: bool = True
    log_dir: str = './logs'
    
    # Integration settings
    face_recognition_endpoint: str = None  # For integration with existing system
    
    def __post_init__(self):
        if self.rule_based is None:
            self.rule_based = RuleBasedConfig()
        if self.cnn_antispoof is None:
            self.cnn_antispoof = CNNAntiSpoofConfig()
        if self.fusion is None:
            self.fusion = FusionConfig()


def get_default_config() -> SystemConfig:
    """Get default system configuration"""
    return SystemConfig()


def get_training_config() -> SystemConfig:
    """Get configuration optimized for training"""
    config = SystemConfig()
    config.cnn_antispoof.batch_size = 64
    config.cnn_antispoof.num_epochs = 100
    config.cnn_antispoof.use_augmentation = True
    config.cnn_antispoof.augmentation_strength = 'strong'
    return config


def get_inference_config() -> SystemConfig:
    """Get configuration optimized for inference"""
    config = SystemConfig()
    config.cnn_antispoof.tta_enabled = False  # Disabled for speed
    config.fusion.fusion_mode = 'weighted'  # Use weighted fusion for webcam compatibility
    config.rule_based.min_detection_confidence = 0.7
    return config


def get_config() -> SystemConfig:
    """Alias for get_default_config() - for backward compatibility"""
    return get_default_config()
