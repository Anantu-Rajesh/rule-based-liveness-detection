"""
Utility functions for liveness detection
Includes video capture, visualization, and helpers
"""

import cv2
import numpy as np
from typing import Optional, Tuple
import time


class VideoCapture:
    """
    Enhanced video capture with FPS tracking
    """
    
    def __init__(self, camera_index: int = 0, 
                 width: int = 640, 
                 height: int = 480,
                 fps: int = 30):
        """
        Initialize video capture
        
        Args:
            camera_index: Camera device index
            width: Frame width
            height: Frame height
            fps: Target FPS
        """
        self.cap = cv2.VideoCapture(camera_index)
        
        # Set properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        
        # FPS tracking
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_index}")
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read frame from camera
        
        Returns:
            (success, frame) tuple
        """
        ret, frame = self.cap.read()
        
        if ret:
            self._update_fps()
        
        return ret, frame
    
    def _update_fps(self):
        """Update FPS counter"""
        self.fps_frame_count += 1
        
        elapsed = time.time() - self.fps_start_time
        if elapsed >= 1.0:
            self.current_fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
    
    def get_fps(self) -> float:
        """Get current FPS"""
        return self.current_fps
    
    def release(self):
        """Release camera"""
        if self.cap:
            self.cap.release()
    
    def __del__(self):
        """Cleanup"""
        self.release()


def draw_face_bbox(frame: np.ndarray, 
                   bbox: Tuple[int, int, int, int],
                   color: Tuple[int, int, int] = (0, 255, 0),
                   thickness: int = 2,
                   label: Optional[str] = None) -> np.ndarray:
    """
    Draw face bounding box on frame
    
    Args:
        frame: Image frame
        bbox: Bounding box (x, y, w, h)
        color: Box color (B, G, R)
        thickness: Line thickness
        label: Optional label text
        
    Returns:
        Frame with drawn bbox
    """
    x, y, w, h = bbox
    
    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    
    # Draw label if provided
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        
        # Draw background rectangle
        cv2.rectangle(frame, 
                     (x, y - text_h - 10), 
                     (x + text_w, y),
                     color, -1)
        
        # Draw text
        cv2.putText(frame, label, (x, y - 5), 
                   font, font_scale, (255, 255, 255), 
                   font_thickness)
    
    return frame


def draw_landmarks(frame: np.ndarray,
                   landmarks: np.ndarray,
                   color: Tuple[int, int, int] = (0, 255, 0),
                   radius: int = 1) -> np.ndarray:
    """
    Draw facial landmarks on frame
    
    Args:
        frame: Image frame
        landmarks: Landmark coordinates (N, 2)
        color: Point color (B, G, R)
        radius: Point radius
        
    Returns:
        Frame with drawn landmarks
    """
    for x, y in landmarks:
        cv2.circle(frame, (int(x), int(y)), radius, color, -1)
    
    return frame


def put_text_multiline(frame: np.ndarray,
                       text: str,
                       position: Tuple[int, int],
                       font: int = cv2.FONT_HERSHEY_SIMPLEX,
                       font_scale: float = 0.6,
                       color: Tuple[int, int, int] = (255, 255, 255),
                       thickness: int = 2,
                       line_spacing: int = 30) -> np.ndarray:
    """
    Put multi-line text on frame
    
    Args:
        frame: Image frame
        text: Text (use \n for line breaks)
        position: Starting position (x, y)
        font: OpenCV font
        font_scale: Font scale
        color: Text color (B, G, R)
        thickness: Text thickness
        line_spacing: Spacing between lines
        
    Returns:
        Frame with text
    """
    x, y = position
    
    for i, line in enumerate(text.split('\n')):
        y_pos = y + i * line_spacing
        cv2.putText(frame, line, (x, y_pos), 
                   font, font_scale, color, thickness)
    
    return frame


def create_info_overlay(frame: np.ndarray,
                       info_dict: dict,
                       position: Tuple[int, int] = (10, 30),
                       bg_color: Tuple[int, int, int] = (0, 0, 0),
                       alpha: float = 0.6) -> np.ndarray:
    """
    Create semi-transparent info overlay
    
    Args:
        frame: Image frame
        info_dict: Dictionary of info to display
        position: Top-left position
        bg_color: Background color
        alpha: Transparency (0-1)
        
    Returns:
        Frame with overlay
    """
    # Create overlay
    overlay = frame.copy()
    
    # Calculate overlay size
    lines = [f"{k}: {v}" for k, v in info_dict.items()]
    max_width = max(len(line) for line in lines) * 10 + 20
    height = len(lines) * 30 + 20
    
    x, y = position
    
    # Draw background rectangle
    cv2.rectangle(overlay, (x, y), (x + max_width, y + height), 
                 bg_color, -1)
    
    # Blend overlay
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    
    # Draw text
    text = '\n'.join(lines)
    frame = put_text_multiline(frame, text, (x + 10, y + 25))
    
    return frame


def draw_progress_bar(frame: np.ndarray,
                     progress: float,
                     position: Tuple[int, int],
                     size: Tuple[int, int] = (200, 20),
                     color: Tuple[int, int, int] = (0, 255, 0),
                     bg_color: Tuple[int, int, int] = (50, 50, 50)) -> np.ndarray:
    """
    Draw progress bar
    
    Args:
        frame: Image frame
        progress: Progress value (0-1)
        position: Top-left position
        size: Bar size (width, height)
        color: Bar color
        bg_color: Background color
        
    Returns:
        Frame with progress bar
    """
    x, y = position
    width, height = size
    
    progress = np.clip(progress, 0.0, 1.0)
    fill_width = int(width * progress)
    
    # Draw background
    cv2.rectangle(frame, (x, y), (x + width, y + height), bg_color, -1)
    
    # Draw fill
    if fill_width > 0:
        cv2.rectangle(frame, (x, y), (x + fill_width, y + height), color, -1)
    
    # Draw border
    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 1)
    
    return frame


def resize_with_aspect_ratio(image: np.ndarray,
                             target_size: Tuple[int, int],
                             pad_color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        target_size: Target size (width, height)
        pad_color: Padding color
        
    Returns:
        Resized and padded image
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    
    # Calculate new size
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize
    resized = cv2.resize(image, (new_w, new_h))
    
    # Create padded image
    padded = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    
    # Calculate padding offsets
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    
    # Place resized image
    padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return padded


def calculate_face_quality(bbox: Tuple[int, int, int, int],
                          frame_shape: Tuple[int, int],
                          min_size: Tuple[int, int] = (100, 100)) -> float:
    """
    Calculate face quality score based on size and position
    
    Args:
        bbox: Face bounding box (x, y, w, h)
        frame_shape: Frame size (height, width)
        min_size: Minimum acceptable face size
        
    Returns:
        Quality score (0-1)
    """
    x, y, w, h = bbox
    frame_h, frame_w = frame_shape
    
    # Size score
    size_score = min(1.0, (w * h) / (min_size[0] * min_size[1]))
    
    # Position score (prefer centered faces)
    center_x = x + w / 2
    center_y = y + h / 2
    frame_center_x = frame_w / 2
    frame_center_y = frame_h / 2
    
    dist = np.sqrt((center_x - frame_center_x)**2 + (center_y - frame_center_y)**2)
    max_dist = np.sqrt(frame_center_x**2 + frame_center_y**2)
    position_score = 1.0 - (dist / max_dist)
    
    # Combined score
    quality = 0.7 * size_score + 0.3 * position_score
    
    return quality
