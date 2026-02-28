"""
Signal Extraction for Liveness Detection
Computes EAR (Eye Aspect Ratio), MAR (Mouth Aspect Ratio), and Head Pose
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass

from .landmark_detector import FaceLandmarks, LandmarkDetector


@dataclass
class LivenessSignals:
    """Container for extracted liveness signals"""
    ear_left: float
    ear_right: float
    ear_avg: float
    mar: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    timestamp: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'ear_left': self.ear_left,
            'ear_right': self.ear_right,
            'ear_avg': self.ear_avg,
            'mar': self.mar,
            'head_yaw': self.head_yaw,
            'head_pitch': self.head_pitch,
            'head_roll': self.head_roll,
            'timestamp': self.timestamp
        }


class SignalExtractor:
    """
    Extracts liveness signals from facial landmarks
    Implements proven computer vision algorithms
    """
    
    def __init__(self, landmark_detector: LandmarkDetector):
        """
        Initialize signal extractor
        
        Args:
            landmark_detector: Initialized LandmarkDetector instance
        """
        self.detector = landmark_detector
        
        # Camera intrinsic parameters (approximate for typical webcam)
        self.focal_length = 1.0
        self.camera_matrix = None
        self.dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion
        
    def extract(self, frame: np.ndarray, face_landmarks: FaceLandmarks, 
                timestamp: float) -> Optional[LivenessSignals]:
        """
        Extract all liveness signals from face landmarks
        
        Args:
            frame: Current video frame
            face_landmarks: Detected face landmarks
            timestamp: Current timestamp in seconds
            
        Returns:
            LivenessSignals object with all computed signals
        """
        if face_landmarks is None:
            return None
        
        # Initialize camera matrix if needed
        if self.camera_matrix is None:
            h, w = frame.shape[:2]
            self._initialize_camera_matrix(w, h)
        
        # Extract EAR
        ear_left, ear_right, ear_avg = self._compute_ear(face_landmarks)
        
        # Extract MAR
        mar = self._compute_mar(face_landmarks)
        
        # Clamp values to reasonable ranges (prevent outliers)
        ear_left = np.clip(ear_left, 0.0, 1.0)
        ear_right = np.clip(ear_right, 0.0, 1.0)
        ear_avg = np.clip(ear_avg, 0.0, 1.0)
        mar = np.clip(mar, 0.0, 1.5)  # MAR can be slightly > 1 for very wide smile
        
        # Extract head pose
        yaw, pitch, roll = self._compute_head_pose(frame, face_landmarks)
        
        return LivenessSignals(
            ear_left=ear_left,
            ear_right=ear_right,
            ear_avg=ear_avg,
            mar=mar,
            head_yaw=yaw,
            head_pitch=pitch,
            head_roll=roll,
            timestamp=timestamp
        )
    
    def _compute_ear(self, face_landmarks: FaceLandmarks) -> Tuple[float, float, float]:
        """
        Compute Eye Aspect Ratio (EAR)
        
        EAR formula: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        where p1-p6 are the eye landmark points
        
        Returns:
            (ear_left, ear_right, ear_avg)
        """
        left_eye, right_eye = self.detector.get_eye_landmarks(face_landmarks)
        
        # Compute EAR for left eye
        ear_left = self._eye_aspect_ratio(left_eye)
        
        # Compute EAR for right eye
        ear_right = self._eye_aspect_ratio(right_eye)
        
        # Average EAR
        ear_avg = (ear_left + ear_right) / 2.0
        
        return ear_left, ear_right, ear_avg
    
    def _eye_aspect_ratio(self, eye_landmarks: np.ndarray) -> float:
        """
        Calculate EAR for a single eye
        
        Args:
            eye_landmarks: 6 landmark points for eye (x, y coordinates)
            
        Returns:
            EAR value
        """
        # Vertical eye distances
        vertical_1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        vertical_2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        
        # Horizontal eye distance
        horizontal = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        
        # Compute EAR
        if horizontal < 1e-6:  # Avoid division by zero
            return 0.0
        
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        
        return ear
    
    def _compute_mar(self, face_landmarks: FaceLandmarks) -> float:
        """
        Compute Mouth Aspect Ratio (MAR)
        
        MAR formula: ||top-bottom|| / ||left-right||
        Simple ratio of vertical to horizontal mouth opening
        
        Returns:
            MAR value (typically 0.2-0.6)
        """
        pixel_coords = face_landmarks.get_pixel_coords()
        
        # Use specific key points for reliable MAR
        # MediaPipe indices: 61=left corner, 291=right corner, 0=top lip center, 17=bottom lip center
        left_corner = pixel_coords[61][:2]   # Left mouth corner
        right_corner = pixel_coords[291][:2]  # Right mouth corner
        top_lip = pixel_coords[13][:2]        # Upper lip top
        bottom_lip = pixel_coords[14][:2]     # Lower lip bottom
        
        # Calculate distances
        vertical = np.linalg.norm(top_lip - bottom_lip)
        horizontal = np.linalg.norm(left_corner - right_corner)
        
        # Compute MAR
        if horizontal < 1e-6:  # Avoid division by zero
            return 0.0
        
        mar = vertical / horizontal
        
        return mar
    
    def _compute_head_pose(self, frame: np.ndarray, 
                          face_landmarks: FaceLandmarks) -> Tuple[float, float, float]:
        """
        Compute head pose (yaw, pitch, roll) using solvePnP
        
        Args:
            frame: Current video frame
            face_landmarks: Detected face landmarks
            
        Returns:
            (yaw, pitch, roll) in degrees
        """
        # Get 2D image points
        image_points = self.detector.get_head_pose_points(face_landmarks)
        
        # Get 3D model points
        model_points = self.detector.MODEL_POINTS_3D
        
        # Solve PnP
        success, rotation_vec, translation_vec = cv2.solvePnP(
            model_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return 0.0, 0.0, 0.0
        
        # Convert rotation vector to rotation matrix
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        
        # Decompose rotation matrix to extract Euler angles
        yaw, pitch, roll = self._rotation_matrix_to_euler_angles(rotation_mat)
        
        # Clamp angles to reasonable ranges to avoid wrapping issues
        # Head turns beyond ±90° are unrealistic for liveness detection
        yaw = np.clip(yaw, -90, 90)
        pitch = np.clip(pitch, -90, 90)
        roll = np.clip(roll, -90, 90)
        
        return yaw, pitch, roll
    
    def _rotation_matrix_to_euler_angles(self, R: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert rotation matrix to Euler angles (yaw, pitch, roll)
        
        Args:
            R: 3x3 rotation matrix
            
        Returns:
            (yaw, pitch, roll) in degrees
        """
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])  # roll
            y = np.arctan2(-R[2, 0], sy)       # pitch
            z = np.arctan2(R[1, 0], R[0, 0])   # yaw
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])  # roll
            y = np.arctan2(-R[2, 0], sy)       # pitch
            z = 0                               # yaw
        
        # Convert to degrees
        yaw = np.degrees(z)
        pitch = np.degrees(y)
        roll = np.degrees(x)
        
        return yaw, pitch, roll
    
    def _initialize_camera_matrix(self, width: int, height: int):
        """
        Initialize camera intrinsic matrix
        Uses approximate focal length for typical webcam
        
        Args:
            width: Frame width
            height: Frame height
        """
        focal_length = width
        center = (width / 2, height / 2)
        
        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
    
    def is_blink_detected(self, ear: float, threshold: float = 0.21) -> bool:
        """
        Detect if eye is blinking based on EAR threshold
        
        Args:
            ear: Current EAR value
            threshold: EAR threshold for blink detection
            
        Returns:
            True if blink detected
        """
        return ear < threshold
    
    def is_smile_detected(self, mar: float, threshold: float = 0.5) -> bool:
        """
        Detect if person is smiling based on MAR threshold
        
        Args:
            mar: Current MAR value
            threshold: MAR threshold for smile detection
            
        Returns:
            True if smile detected
        """
        return mar > threshold
    
    def is_head_turned(self, yaw: float, pitch: float, 
                       yaw_threshold: float = 20.0,
                       pitch_threshold: float = 15.0) -> Tuple[bool, str]:
        """
        Detect if head is significantly turned
        
        Args:
            yaw: Current yaw angle
            pitch: Current pitch angle
            yaw_threshold: Threshold for yaw detection
            pitch_threshold: Threshold for pitch detection
            
        Returns:
            (is_turned, direction) where direction is 'left', 'right', 'up', 'down', or 'none'
        """
        if abs(yaw) > yaw_threshold:
            return True, 'left' if yaw < 0 else 'right'
        elif abs(pitch) > pitch_threshold:
            return True, 'up' if pitch < 0 else 'down'
        else:
            return False, 'none'
