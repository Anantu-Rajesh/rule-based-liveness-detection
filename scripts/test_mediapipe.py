"""
Test MediaPipe installation and diagnose import issues
"""

import sys

print("="*60)
print("MediaPipe Installation Diagnostic")
print("="*60)

# Test 1: Import mediapipe
print("\n[Test 1] Importing mediapipe...")
try:
    import mediapipe as mp
    print(f"✓ MediaPipe imported successfully")
    print(f"  Version: {mp.__version__}")
except Exception as e:
    print(f"✗ Failed to import mediapipe: {e}")
    sys.exit(1)

# Test 2: Check for solutions module
print("\n[Test 2] Checking for solutions module...")
if hasattr(mp, 'solutions'):
    print(f"✓ mp.solutions exists")
    print(f"  Available solutions: {dir(mp.solutions)}")
else:
    print(f"✗ mp.solutions not found")
    print(f"  Available attributes: {[x for x in dir(mp) if not x.startswith('_')]}")

# Test 3: Import FaceMesh
print("\n[Test 3] Importing FaceMesh...")
try:
    if hasattr(mp, 'solutions'):
        from mediapipe.solutions import face_mesh
        print(f"✓ Imported via mp.solutions.face_mesh")
    else:
        from mediapipe.python.solutions import face_mesh
        print(f"✓ Imported via mediapipe.python.solutions.face_mesh")
except Exception as e:
    print(f"✗ Failed to import face_mesh: {e}")
    sys.exit(1)

# Test 4: Create FaceMesh instance
print("\n[Test 4] Creating FaceMesh instance...")
try:
    face_mesh_detector = face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    print(f"✓ FaceMesh instance created successfully")
    face_mesh_detector.close()
except Exception as e:
    print(f"✗ Failed to create FaceMesh: {e}")
    sys.exit(1)

# Test 5: Test with sample image
print("\n[Test 5] Testing with camera...")
try:
    import cv2
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(f"⚠ Camera not available, skipping camera test")
    else:
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            face_mesh_detector = face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh_detector.process(rgb_frame)
            
            if results.multi_face_landmarks:
                print(f"✓ Face detection working! Found {len(results.multi_face_landmarks)} face(s)")
            else:
                print(f"⚠ No faces detected (this is OK if no face in frame)")
            
            face_mesh_detector.close()
        else:
            print(f"⚠ Could not read frame from camera")
except Exception as e:
    print(f"✗ Camera test failed: {e}")

print("\n" + "="*60)
print("Diagnostic Complete!")
print("="*60)
print("\nIf all tests passed, MediaPipe is properly configured.")
print("You can now run: python scripts/demo.py")
