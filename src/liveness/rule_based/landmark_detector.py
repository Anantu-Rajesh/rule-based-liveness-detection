"""
MediaPipe Face Mesh Landmark Detector
Production wrapper for MediaPipe Face Mesh with 478 landmarks
Compatible with MediaPipe 0.10+
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass
import urllib.request
import os

# Import MediaPipe (0.10+ API)
import mediapipe as mp


@dataclass
class FaceLandmarks:
    """Container for face landmarks and metadata"""
    landmarks: np.ndarray  # Shape: (478, 3) - x, y, z coordinates
    frame_shape: Tuple[int, int]  # (height, width)
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    
    def get_pixel_coords(self) -> np.ndarray:
        """Convert normalized landmarks to pixel coordinates"""
        h, w = self.frame_shape
        pixel_coords = self.landmarks.copy()
        pixel_coords[:, 0] = pixel_coords[:, 0] * w
        pixel_coords[:, 1] = pixel_coords[:, 1] * h
        return pixel_coords.astype(np.int32)


class LandmarkDetector:
    """
    Wrapper for MediaPipe Face Mesh
    Provides efficient face landmark detection with single-face enforcement
    """
    
    # MediaPipe landmark indices for specific regions
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    
    # Mouth landmarks (simplified for MAR calculation)
    # [left_corner, top_lip_center, right_corner, bottom_lip_center, upper_lip_top, lower_lip_bottom]
    MOUTH_INDICES = [61, 0, 291, 17, 13, 14]  # Key points for MAR
    OUTER_LIPS_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375]  # Full outer contour
    INNER_LIPS_INDICES = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324]
    
    FACE_OVAL_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                         397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                         172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
    
    # 3D model points for head pose estimation (canonical face model)
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),            # Nose tip (index 1)
        (0.0, -330.0, -65.0),       # Chin (index 152)
        (-225.0, 170.0, -135.0),    # Left eye left corner (index 33)
        (225.0, 170.0, -135.0),     # Right eye right corner (index 263)
        (-150.0, -150.0, -125.0),   # Left mouth corner (index 61)
        (150.0, -150.0, -125.0)     # Right mouth corner (index 291)
    ], dtype=np.float64)
    
    IMAGE_POINTS_INDICES = [1, 152, 33, 263, 61, 291]
    
    def __init__(self, 
                 max_num_faces: int = 1,
                 min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.7,
                 refine_landmarks: bool = True):
        """
        Initialize MediaPipe Face Mesh
        
        Args:
            max_num_faces: Maximum number of faces to detect (enforce 1 for liveness)
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            refine_landmarks: Enable iris and mouth refinement
        """
        self.max_num_faces = max_num_faces
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        # Download model if needed
        self.model_path = self._ensure_model_file()
        
        # Create FaceLandmarker with 0.10+ API
        base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.frame_timestamp_ms = 0
        self._last_detection = None
    
    def _ensure_model_file(self) -> str:
        """Download face landmarker model if not present"""
        model_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'models')
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, 'face_landmarker.task')
        
        if not os.path.exists(model_path):
            print("Downloading MediaPipe Face Landmarker model...")
            model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            try:
                urllib.request.urlretrieve(model_url, model_path)
                print(f"Model downloaded to {model_path}")
            except Exception as e:
                print(f"Error downloading model: {e}")
                print("Please download manually from:")
                print(model_url)
                raise
        
        return model_path
        
    def detect(self, frame: np.ndarray) -> Optional[FaceLandmarks]:
        """
        Detect face landmarks in frame
        
        Args:
            frame: BGR image from camera
            
        Returns:
            FaceLandmarks object if exactly one face detected, None otherwise
        """
        if frame is None or frame.size == 0:
            return None
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process with FaceLandmarker (0.10+ API)
        self.frame_timestamp_ms += 33  # ~30fps
        results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
        
        # Enforce single face detection
        if not results.face_landmarks or len(results.face_landmarks) != 1:
            self._last_detection = None
            return None
        
        # Extract landmarks
        face_landmarks_list = results.face_landmarks[0]
        
        # Convert to numpy array (478 landmarks x 3 coordinates)
        landmarks = np.array([
            [lm.x, lm.y, lm.z] 
            for lm in face_landmarks_list
        ])
        
        # Calculate bounding box
        bbox = self._calculate_bbox(landmarks, (h, w))
        
        # Calculate confidence (based on detection stability)
        confidence = self._calculate_confidence(landmarks)
        
        face_lm = FaceLandmarks(
            landmarks=landmarks,
            frame_shape=(h, w),
            bbox=bbox,
            confidence=confidence
        )
        
        self._last_detection = face_lm
        return face_lm
    
    def _calculate_bbox(self, landmarks: np.ndarray, frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Calculate bounding box from landmarks"""
        h, w = frame_shape
        
        # Use face oval landmarks for bbox
        face_oval_lm = landmarks[self.FACE_OVAL_INDICES]
        
        x_min = np.min(face_oval_lm[:, 0]) * w
        x_max = np.max(face_oval_lm[:, 0]) * w
        y_min = np.min(face_oval_lm[:, 1]) * h
        y_max = np.max(face_oval_lm[:, 1]) * h
        
        x = int(x_min)
        y = int(y_min)
        bbox_w = int(x_max - x_min)
        bbox_h = int(y_max - y_min)
        
        return (x, y, bbox_w, bbox_h)
    
    def _calculate_confidence(self, landmarks: np.ndarray) -> float:
        """
        Calculate detection confidence based on landmark stability
        Higher z-variance indicates less confidence
        """
        if self._last_detection is None:
            return 0.9
        
        # Check z-coordinate variance (depth stability)
        z_coords = landmarks[:, 2]
        z_variance = np.var(z_coords)
        
        # Convert variance to confidence score
        confidence = max(0.5, min(1.0, 1.0 - z_variance * 10))
        
        return confidence
    
    def get_eye_landmarks(self, face_landmarks: FaceLandmarks) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get left and right eye landmarks in pixel coordinates
        
        Returns:
            (left_eye, right_eye) as pixel coordinate arrays
        """
        pixel_coords = face_landmarks.get_pixel_coords()
        left_eye = pixel_coords[self.LEFT_EYE_INDICES]
        right_eye = pixel_coords[self.RIGHT_EYE_INDICES]
        return left_eye, right_eye
    
    def get_mouth_landmarks(self, face_landmarks: FaceLandmarks) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get outer and inner mouth landmarks in pixel coordinates
        
        Returns:
            (outer_lips, inner_lips) as pixel coordinate arrays
        """
        pixel_coords = face_landmarks.get_pixel_coords()
        outer_lips = pixel_coords[self.OUTER_LIPS_INDICES]
        inner_lips = pixel_coords[self.INNER_LIPS_INDICES]
        return outer_lips, inner_lips
    
    def get_head_pose_points(self, face_landmarks: FaceLandmarks) -> np.ndarray:
        """
        Get 2D image points for head pose estimation
        
        Returns:
            6x2 array of key facial points in pixel coordinates
        """
        pixel_coords = face_landmarks.get_pixel_coords()
        image_points = pixel_coords[self.IMAGE_POINTS_INDICES][:, :2]  # Only x, y
        return image_points.astype(np.float64)
    
    def release(self):
        """Release MediaPipe resources"""
        if hasattr(self, 'landmarker') and self.landmarker:
            self.landmarker.close()
    
    def __del__(self):
        """Cleanup on deletion"""
        self.release()
