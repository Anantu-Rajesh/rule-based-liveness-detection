"""
Visualization utilities for liveness detection
"""

import cv2
import numpy as np
from typing import Optional, Dict, Tuple

from ..liveness.rule_based.challenge_engine import Challenge, ChallengeType
from ..liveness.rule_based.state_machine import VerificationState
from ..liveness.rule_based.active_liveness import LivenessResult


class LivenessVisualizer:
    """
    Visualizer for liveness detection system
    Draws overlays, instructions, and status information
    """
    
    # Color scheme
    COLOR_SUCCESS = (0, 255, 0)      # Green
    COLOR_FAILURE = (0, 0, 255)      # Red
    COLOR_WARNING = (0, 165, 255)    # Orange
    COLOR_INFO = (255, 255, 0)       # Cyan
    COLOR_WHITE = (255, 255, 255)
    COLOR_BLACK = (0, 0, 0)
    
    def __init__(self):
        """Initialize visualizer"""
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.thickness = 2
        
    def draw_challenge_instruction(self,
                                  frame: np.ndarray,
                                  challenge: Challenge,
                                  remaining_time: float) -> np.ndarray:
        """
        Draw challenge instruction overlay
        
        Args:
            frame: Input frame
            challenge: Current challenge
            remaining_time: Remaining time in seconds
            
        Returns:
            Frame with overlay
        """
        h, w = frame.shape[:2]
        
        # Draw instruction box at top
        instruction = challenge.instruction
        
        # Background box
        box_height = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, box_height), 
                     self.COLOR_BLACK, -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Instruction text
        cv2.putText(frame, instruction, (20, 40),
                   self.font, 1.0, self.COLOR_INFO, 2)
        
        # Timer
        timer_text = f"Time: {remaining_time:.1f}s"
        timer_color = self.COLOR_SUCCESS if remaining_time > 3 else self.COLOR_FAILURE
        cv2.putText(frame, timer_text, (w - 200, 40),
                   self.font, 0.8, timer_color, 2)
        
        # Progress bar
        progress = 1.0 - (remaining_time / challenge.timeout)
        self._draw_progress_bar(frame, progress, (20, 60), (w - 40, 15))
        
        return frame
    
    def draw_challenge_success(self,
                              frame: np.ndarray,
                              challenge_name: str = "Challenge") -> np.ndarray:
        """
        Draw large SUCCESS notification between challenges
        
        Args:
            frame: Input frame
            challenge_name: Name of completed challenge
            
        Returns:
            Frame with success overlay
        """
        h, w = frame.shape[:2]
        
        # Semi-transparent green overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h//3), (w, 2*h//3), self.COLOR_SUCCESS, -1)
        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
        
        # Large SUCCESS text
        success_text = "SUCCESS!"
        text_size = cv2.getTextSize(success_text, self.font, 2.5, 4)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h // 2 - 20
        
        # Shadow effect
        cv2.putText(frame, success_text, (text_x + 3, text_y + 3),
                   self.font, 2.5, self.COLOR_BLACK, 4)
        cv2.putText(frame, success_text, (text_x, text_y),
                   self.font, 2.5, self.COLOR_WHITE, 4)
        
        # Challenge name
        sub_text = f"{challenge_name} completed"
        sub_size = cv2.getTextSize(sub_text, self.font, 0.8, 2)[0]
        sub_x = (w - sub_size[0]) // 2
        sub_y = h // 2 + 40
        
        cv2.putText(frame, sub_text, (sub_x, sub_y),
                   self.font, 0.8, self.COLOR_WHITE, 2)
        
        return frame
    
    def draw_state_info(self,
                       frame: np.ndarray,
                       state: VerificationState,
                       progress: Dict) -> np.ndarray:
        """
        Draw verification state information
        
        Args:
            frame: Input frame
            state: Current verification state
            progress: Progress dictionary
            
        Returns:
            Frame with info
        """
        h, w = frame.shape[:2]
        
        # State indicator in top-right
        state_text = state.name.replace('_', ' ').title()
        state_color = self._get_state_color(state)
        
        # Background
        text_size = cv2.getTextSize(state_text, self.font, 0.6, 2)[0]
        cv2.rectangle(frame, 
                     (w - text_size[0] - 20, h - 100),
                     (w, h - 70),
                     state_color, -1)
        
        # Text
        cv2.putText(frame, state_text, 
                   (w - text_size[0] - 10, h - 80),
                   self.font, 0.6, self.COLOR_WHITE, 2)
        
        # Progress info
        progress_text = f"Challenge: {progress['current_challenge_idx'] + 1}/{progress['total_challenges']}"
        cv2.putText(frame, progress_text,
                   (w - 200, h - 50),
                   self.font, 0.5, self.COLOR_WHITE, 1)
        
        return frame
    
    def draw_result_overlay(self,
                          frame: np.ndarray,
                          result: LivenessResult) -> np.ndarray:
        """
        Draw final result overlay
        
        Args:
            frame: Input frame
            result: Liveness result
            
        Returns:
            Frame with result overlay
        """
        h, w = frame.shape[:2]
        
        # Full screen overlay
        overlay = frame.copy()
        color = self.COLOR_SUCCESS if result.is_live else self.COLOR_FAILURE
        alpha = 0.3
        
        cv2.rectangle(overlay, (0, 0), (w, h), color, -1)
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        
        # Result text
        status = "VERIFIED" if result.is_live else "FAILED"
        text_size = cv2.getTextSize(status, self.font, 2.0, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h // 2
        
        # Text with outline
        cv2.putText(frame, status, (text_x, text_y),
                   self.font, 2.0, self.COLOR_BLACK, 8)
        cv2.putText(frame, status, (text_x, text_y),
                   self.font, 2.0, self.COLOR_WHITE, 3)
        
        # Confidence
        conf_text = f"Confidence: {result.confidence:.1%}"
        conf_size = cv2.getTextSize(conf_text, self.font, 1.0, 2)[0]
        conf_x = (w - conf_size[0]) // 2
        cv2.putText(frame, conf_text, (conf_x, text_y + 60),
                   self.font, 1.0, self.COLOR_WHITE, 2)
        
        return frame
    
    def draw_metrics_panel(self,
                         frame: np.ndarray,
                         metrics: Dict,
                         position: Tuple[int, int] = (10, 100)) -> np.ndarray:
        """
        Draw metrics panel
        
        Args:
            frame: Input frame
            metrics: Metrics dictionary
            position: Panel position
            
        Returns:
            Frame with metrics panel
        """
        x, y = position
        line_height = 25
        
        # Background
        panel_height = len(metrics) * line_height + 20
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + 300, y + panel_height),
                     self.COLOR_BLACK, -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Draw metrics
        for i, (key, value) in enumerate(metrics.items()):
            text = f"{key}: {value}"
            cv2.putText(frame, text, (x + 10, y + 25 + i * line_height),
                       self.font, 0.5, self.COLOR_WHITE, 1)
        
        return frame
    
    def _draw_progress_bar(self,
                          frame: np.ndarray,
                          progress: float,
                          position: Tuple[int, int],
                          size: Tuple[int, int]):
        """Draw progress bar"""
        x, y = position
        width, height = size
        
        progress = np.clip(progress, 0.0, 1.0)
        fill_width = int(width * progress)
        
        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + height),
                     (50, 50, 50), -1)
        
        # Fill
        if fill_width > 0:
            color = self.COLOR_SUCCESS if progress < 0.8 else self.COLOR_FAILURE
            cv2.rectangle(frame, (x, y), (x + fill_width, y + height),
                         color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + height),
                     self.COLOR_WHITE, 1)
    
    def _get_state_color(self, state: VerificationState) -> Tuple[int, int, int]:
        """Get color for verification state"""
        if state in [VerificationState.CHALLENGE_SUCCESS, VerificationState.SESSION_COMPLETE]:
            return self.COLOR_SUCCESS
        elif state in [VerificationState.CHALLENGE_FAILED, VerificationState.SESSION_FAILED]:
            return self.COLOR_FAILURE
        elif state == VerificationState.WAITING_FOR_FACE:
            return self.COLOR_WARNING
        else:
            return self.COLOR_INFO
    
    def draw_challenge_scores(self,
                            frame: np.ndarray,
                            challenges: list) -> np.ndarray:
        """
        Draw individual challenge scores on screen
        Shows each completed challenge with its confidence
        
        Args:
            frame: Input frame
            challenges: List of Challenge objects
            
        Returns:
            Frame with challenge scores
        """
        h, w = frame.shape[:2]
        
        # Panel position (bottom left)
        panel_x = 20
        panel_y = h - 200
        line_height = 35
        
        # Background panel
        panel_height = len(challenges) * line_height + 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y - 10), 
                     (panel_x + 400, panel_y + panel_height),
                     self.COLOR_BLACK, -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "CHALLENGE SCORES:", (panel_x + 10, panel_y + 20),
                   self.font, 0.7, self.COLOR_INFO, 2)
        
        # Draw each challenge
        for i, challenge in enumerate(challenges):
            y_pos = panel_y + 50 + (i * line_height)
            
            # Challenge name
            name = challenge.challenge_type.value.replace('_', ' ').title()
            
            # Status icon and color
            if challenge.completed:
                if challenge.success:
                    icon = "✓"
                    color = self.COLOR_SUCCESS
                    status_text = f"{challenge.confidence:.0%}"
                else:
                    icon = "✗"
                    color = self.COLOR_FAILURE
                    status_text = "FAILED"
            else:
                icon = "○"
                color = (128, 128, 128)  # Gray
                status_text = "Pending"
            
            # Draw challenge info
            text = f"{icon} Task {i+1}: {name}"
            cv2.putText(frame, text, (panel_x + 10, y_pos),
                       self.font, 0.6, color, 2)
            
            # Draw confidence/status
            cv2.putText(frame, status_text, (panel_x + 280, y_pos),
                       self.font, 0.6, color, 2)
        
        return frame


def create_visualizer() -> LivenessVisualizer:
    """Factory function to create visualizer"""
    return LivenessVisualizer()
