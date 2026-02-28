"""
Debug script to check landmark values and signal calculations
"""

import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.liveness.rule_based.landmark_detector import LandmarkDetector
from src.liveness.rule_based.signal_extractor import SignalExtractor

print("Initializing detector...")
detector = LandmarkDetector()
extractor = SignalExtractor(detector)

print("Opening camera...")
cap = cv2.VideoCapture(0)

print("\nPress 'q' to quit")
print("="*60)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect landmarks
    face_lm = detector.detect(frame)
    
    if face_lm:
        # Get mouth landmarks
        outer_lips, inner_lips = detector.get_mouth_landmarks(face_lm)
        
        # Get eye landmarks
        left_eye, right_eye = detector.get_eye_landmarks(face_lm)
        
        print(f"\n{'='*60}")
        print(f"Frame shape: {frame.shape}")
        print(f"Landmarks shape: {face_lm.landmarks.shape}")
        print(f"\nSample normalized landmark (nose tip #1):")
        print(f"  {face_lm.landmarks[1]}")
        
        print(f"\nOuter lips landmarks (pixel coords):")
        print(f"  Shape: {outer_lips.shape}")
        print(f"  Sample points: {outer_lips[:3]}")
        
        print(f"\nLeft eye landmarks (pixel coords):")
        print(f"  Shape: {left_eye.shape}")
        print(f"  Sample points: {left_eye[:3]}")
        
        # Calculate EAR manually
        def compute_ear(eye):
            A = np.linalg.norm(eye[1] - eye[5])
            B = np.linalg.norm(eye[2] - eye[4])
            C = np.linalg.norm(eye[0] - eye[3])
            if C < 1e-6:
                return 0.0
            return (A + B) / (2.0 * C)
        
        ear_left = compute_ear(left_eye)
        ear_right = compute_ear(right_eye)
        ear_avg = (ear_left + ear_right) / 2.0
        
        # Calculate MAR manually
        vertical_1 = np.linalg.norm(outer_lips[1] - outer_lips[7])
        vertical_2 = np.linalg.norm(outer_lips[2] - outer_lips[6])
        vertical_3 = np.linalg.norm(outer_lips[3] - outer_lips[9])
        horizontal = np.linalg.norm(outer_lips[0] - outer_lips[6])
        
        print(f"\nMAR calculation:")
        print(f"  Vertical 1: {vertical_1:.2f}")
        print(f"  Vertical 2: {vertical_2:.2f}")
        print(f"  Vertical 3: {vertical_3:.2f}")
        print(f"  Horizontal: {horizontal:.2f}")
        
        if horizontal > 0:
            mar = (vertical_1 + vertical_2 + vertical_3) / (2.0 * horizontal)
            print(f"  MAR = ({vertical_1:.2f} + {vertical_2:.2f} + {vertical_3:.2f}) / (2 * {horizontal:.2f})")
            print(f"  MAR = {mar:.3f}")
        
        print(f"\nEAR: L={ear_left:.3f}, R={ear_right:.3f}, Avg={ear_avg:.3f}")
        
        # Extract signals using the extractor
        signals = extractor.extract(frame, face_lm, 0.0)
        if signals:
            print(f"\nExtractor results:")
            print(f"  EAR: {signals.ear_avg:.3f}")
            print(f"  MAR: {signals.mar:.3f}")
            print(f"  Yaw: {signals.head_yaw:.1f}°")
            print(f"  Pitch: {signals.head_pitch:.1f}°")
        
        # Draw on frame
        cv2.putText(frame, f"EAR: {ear_avg:.3f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"MAR (manual): {mar:.3f}" if horizontal > 0 else "MAR: N/A", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No face detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow('Debug', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.release()
print("\nDebug session ended")
