"""
Quick test to verify all imports work
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

print("Testing imports...")

try:
    print("1. Importing numpy...")
    import numpy as np
    print("   ✓ NumPy OK")
    
    print("2. Importing OpenCV...")
    import cv2
    print(f"   ✓ OpenCV OK (version: {cv2.__version__})")
    
    print("3. Importing MediaPipe...")
    import mediapipe as mp
    print(f"   ✓ MediaPipe OK (version: {mp.__version__})")
    
    print("4. Importing config...")
    from src.config.config import get_default_config
    print("   ✓ Config OK")
    
    print("5. Importing LandmarkDetector...")
    from src.liveness.rule_based.landmark_detector import LandmarkDetector
    print("   ✓ LandmarkDetector OK")
    
    print("6. Importing SignalExtractor...")
    from src.liveness.rule_based.signal_extractor import SignalExtractor
    print("   ✓ SignalExtractor OK")
    
    print("7. Importing ChallengeEngine...")
    from src.liveness.rule_based.challenge_engine import ChallengeEngine
    print("   ✓ ChallengeEngine OK")
    
    print("8. Importing ActiveLivenessDetector...")
    from src.liveness.rule_based.active_liveness import create_detector
    print("   ✓ ActiveLivenessDetector OK")
    
    print("9. Importing VideoCapture...")
    from src.utils.video_capture import VideoCapture
    print("   ✓ VideoCapture OK")
    
    print("10. Importing LivenessVisualizer...")
    from src.utils.visualization import LivenessVisualizer
    print("   ✓ LivenessVisualizer OK")
    
    print("\n" + "="*50)
    print("All imports successful!")
    print("="*50)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
