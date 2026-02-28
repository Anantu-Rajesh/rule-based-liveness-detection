"""
Test MediaPipe 0.10+ installation and Face Landmarker
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

print("Testing MediaPipe installation...")
print("=" * 50)

try:
    import mediapipe as mp
    print(f"✓ MediaPipe version: {mp.__version__}")
    
    # Test new API (0.10+)
    print("\nTesting MediaPipe 0.10+ API:")
    print(f"  - mp.tasks available: {hasattr(mp, 'tasks')}")
    
    if hasattr(mp, 'tasks'):
        print(f"  - mp.tasks.vision available: {hasattr(mp.tasks, 'vision')}")
        if hasattr(mp.tasks, 'vision'):
            print(f"  - FaceLandmarker available: {hasattr(mp.tasks.vision, 'FaceLandmarker')}")
            print(f"  - FaceLandmarkerOptions available: {hasattr(mp.tasks.vision, 'FaceLandmarkerOptions')}")
    
    print("\nTesting landmark detector import:")
    try:
        from src.liveness.rule_based.landmark_detector import LandmarkDetector
        print("✓ LandmarkDetector imported successfully")
        
        print("\nTesting LandmarkDetector initialization:")
        print("  (This will download the model file if needed...)")
        detector = LandmarkDetector()
        print("✓ LandmarkDetector initialized successfully")
        print(f"  Model path: {detector.model_path}")
        
        detector.release()
        print("\n" + "=" * 50)
        print("SUCCESS! MediaPipe is working correctly.")
        print("\nYou can now run: python scripts/demo.py")
        
    except Exception as e:
        print(f"✗ Error importing/initializing LandmarkDetector: {e}")
        import traceback
        traceback.print_exc()
        
except ImportError as e:
    print(f"✗ Error importing MediaPipe: {e}")
    print("\nPlease install MediaPipe:")
    print("  pip install mediapipe")
except Exception as e:
    print(f"✗ Unexpected error: {e}")
    import traceback
    traceback.print_exc()
