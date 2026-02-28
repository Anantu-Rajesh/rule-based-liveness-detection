"""
Active Liveness Detection - Main Orchestrator
Coordinates all rule-based liveness detection components
"""

import cv2
import time
import numpy as np
from typing import Optional, Dict, Tuple
from dataclasses import dataclass

from .landmark_detector import LandmarkDetector, FaceLandmarks
from .signal_extractor import SignalExtractor, LivenessSignals
from .challenge_engine import ChallengeEngine, Challenge
from .state_machine import LivenessStateMachine, VerificationState
from ...config.config import RuleBasedConfig


@dataclass
class LivenessResult:
    """Result of liveness detection"""
    success: bool
    confidence: float
    message: str
    details: Dict
    
    @property
    def is_live(self) -> bool:
        """Check if subject is live"""
        return self.success and self.confidence > 0.0


class ActiveLivenessDetector:
    """
    Main orchestrator for rule-based active liveness detection
    Implements complete challenge-response verification pipeline
    """
    
    def __init__(self, config: Optional[RuleBasedConfig] = None):
        """
        Initialize active liveness detector
        
        Args:
            config: Configuration object (uses defaults if None)
        """
        if config is None:
            config = RuleBasedConfig()
        
        self.config = config
        
        # Initialize components
        self.landmark_detector = LandmarkDetector(
            max_num_faces=config.max_num_faces,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            refine_landmarks=config.refine_landmarks
        )
        
        self.signal_extractor = SignalExtractor(self.landmark_detector)
        
        self.challenge_engine = ChallengeEngine(
            min_challenges=config.min_challenges,
            max_challenges=config.max_challenges,
            challenge_timeout=config.challenge_timeout,
            total_timeout=config.total_timeout
        )
        
        self.state_machine = LivenessStateMachine(
            ear_threshold=config.ear_blink_threshold,
            mar_threshold=config.mar_smile_threshold,
            yaw_threshold=config.head_yaw_threshold,
            pitch_threshold=config.head_pitch_threshold,
            ear_consec_frames=config.ear_consec_frames,
            mar_consec_frames=config.mar_consec_frames,
            head_consec_frames=config.head_consec_frames
        )
        
        self.current_challenge: Optional[Challenge] = None
        self.session_active = False
        
        # Challenge transition notification
        self.challenge_completed_at = 0.0
        self.last_completed_challenge = None
        self.transition_duration = 2.5  # 2.5 seconds - enough for smile baseline to build
        
    def start_verification(self) -> Challenge:
        """
        Start a new liveness verification session
        
        Returns:
            First challenge to present to user
        """
        self.current_challenge = self.challenge_engine.start_session()
        self.state_machine.reset_for_new_challenge()
        self.session_active = True
        return self.current_challenge
    
    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[LivenessSignals], VerificationState]:
        """
        Process a single video frame
        
        Args:
            frame: BGR image from camera
            
        Returns:
            (signals, state) tuple
        """
        if not self.session_active:
            return None, VerificationState.IDLE
        
        # Detect face landmarks
        face_landmarks = self.landmark_detector.detect(frame)
        
        # Extract signals if face detected
        signals = None
        if face_landmarks:
            timestamp = time.time()
            signals = self.signal_extractor.extract(frame, face_landmarks, timestamp)
        
        # Update state machine
        state = self.state_machine.update(signals, self.current_challenge)
        
        # Handle challenge completion
        if state == VerificationState.CHALLENGE_SUCCESS:
            self._handle_challenge_success()
        elif state == VerificationState.CHALLENGE_FAILED:
            self._handle_challenge_failure()
        
        # Check for timeout
        if self.current_challenge and self.current_challenge.is_expired(time.time()):
            self._handle_challenge_timeout()
        
        # Check for session timeout
        if self.challenge_engine.is_session_expired():
            self._handle_session_timeout()
        
        return signals, state
    
    def _handle_challenge_success(self):
        """Handle successful challenge completion"""
        if self.current_challenge:
            print(f"\n\n[SUCCESS HANDLER] Challenge completed successfully!")
            print(f"[SUCCESS HANDLER] Challenge type: {self.current_challenge.challenge_type.value}")
            print(f"[SUCCESS HANDLER] Challenge idx: {self.challenge_engine.current_challenge_idx}")
            
            # Calculate confidence
            confidence = self.state_machine.get_action_confidence(self.current_challenge)
            print(f"[SUCCESS HANDLER] Calculated confidence: {confidence:.2%}")
            
            # Mark challenge as successful
            self.challenge_engine.mark_challenge_success(
                confidence=confidence,
                metadata={
                    'blink_count': self.state_machine.action_history.blink_count,
                    'smile_detected': self.state_machine.action_history.smile_detected,
                    'head_turns': self.state_machine.action_history.head_turns
                }
            )
            
            # VERIFY it was marked successfully
            completed_challenge = self.challenge_engine.challenges[self.challenge_engine.current_challenge_idx]
            print(f"[SUCCESS HANDLER] VERIFICATION after marking:")
            print(f"  - completed: {completed_challenge.completed}")
            print(f"  - success: {completed_challenge.success}")
            print(f"  - confidence: {completed_challenge.confidence:.2%}")
            
            # Track completion for notification
            self.last_completed_challenge = self.current_challenge
            self.challenge_completed_at = time.time()
            
            # Move to next challenge
            self.current_challenge = self.challenge_engine.advance_to_next_challenge()
            
            if self.current_challenge:
                # Prepare for next challenge
                print(f"\n\n{'='*60}")
                print(f"[RESET] Preparing for challenge #{self.challenge_engine.current_challenge_idx + 1}/{len(self.challenge_engine.challenges)}")
                print(f"[RESET] Challenge type: {self.current_challenge.challenge_type.value}")
                print(f"[RESET] Previous state: {self.state_machine.state.name}")
                self.state_machine.reset_for_new_challenge()
                print(f"[RESET] New state: {self.state_machine.state.name}")
                print(f"{'='*60}\n")
                print(f"→ NEW CHALLENGE: {self.current_challenge.instruction}")
                print(f"   Time limit: {self.current_challenge.timeout}s")
            else:
                # All challenges completed
                self.session_active = False
                self.state_machine.state = VerificationState.SESSION_COMPLETE
                print("\n\n→ ALL CHALLENGES COMPLETED! Calculating result...")
    
    def _handle_challenge_failure(self):
        """Handle challenge failure"""
        if self.current_challenge:
            print(f"\n\n[FAILURE] Challenge FAILED: {self.current_challenge.instruction}")
            print(f"[FAILURE] Challenge type: {self.current_challenge.challenge_type.value}")
            print(f"[FAILURE] Challenge #: {self.challenge_engine.current_challenge_idx + 1}/{len(self.challenge_engine.challenges)}")
            print(f"[FAILURE] State: {self.state_machine.state.name}")
            print(f"[FAILURE] Action history: blinks={self.state_machine.action_history.blink_count}, smiles={self.state_machine.action_history.smile_detected}, turns={self.state_machine.action_history.head_turns}")
            
            self.challenge_engine.mark_challenge_failure(reason="invalid_response")
            self.session_active = False
            self.state_machine.state = VerificationState.SESSION_FAILED
    
    def _handle_challenge_timeout(self):
        """Handle challenge timeout"""
        if self.current_challenge and not self.current_challenge.completed:
            print(f"\n\n[TIMEOUT] Challenge TIMED OUT: {self.current_challenge.instruction}")
            print(f"[TIMEOUT] Challenge type: {self.current_challenge.challenge_type.value}")
            print(f"[TIMEOUT] Challenge #: {self.challenge_engine.current_challenge_idx + 1}/{len(self.challenge_engine.challenges)}")
            print(f"[TIMEOUT] Time limit: {self.current_challenge.timeout}s")
            print(f"[TIMEOUT] State: {self.state_machine.state.name}")
            print(f"[TIMEOUT] Action history: blinks={self.state_machine.action_history.blink_count}, smiles={self.state_machine.action_history.smile_detected}, turns={self.state_machine.action_history.head_turns}")
            
            self.challenge_engine.mark_challenge_failure(reason="timeout")
            self.session_active = False
            self.state_machine.state = VerificationState.SESSION_FAILED
    
    def _handle_session_timeout(self):
        """Handle session timeout"""
        self.session_active = False
        self.state_machine.state = VerificationState.SESSION_FAILED
    
    def get_result(self) -> LivenessResult:
        """
        Get final verification result
        
        Returns:
            LivenessResult object with verification outcome
        """
        if self.session_active:
            return LivenessResult(
                success=False,
                confidence=0.0,
                message="Verification in progress",
                details=self.challenge_engine.get_session_progress()
            )
        
        # Get session summary
        summary = self.challenge_engine.get_session_summary()
        
        print(f"\n[GET_RESULT] === CREATING LIVENESS RESULT ===")
        print(f"[GET_RESULT] summary['session_passed'] = {summary['session_passed']}")
        print(f"[GET_RESULT] summary['average_confidence'] = {summary['average_confidence']:.2%}")
        print(f"[GET_RESULT] summary['successful_challenges'] = {summary['successful_challenges']}")
        print(f"[GET_RESULT] summary['total_challenges'] = {summary['total_challenges']}")
        
        # Determine success
        success = summary['session_passed']
        confidence = summary['average_confidence']
        
        # Generate message
        if success:
            message = f"Liveness verified! Completed {summary['successful_challenges']}/{summary['total_challenges']} challenges"
        else:
            message = f"Verification failed. Completed {summary['successful_challenges']}/{summary['total_challenges']} challenges"
        
        return LivenessResult(
            success=success,
            confidence=confidence,
            message=message,
            details=summary
        )
    
    def get_current_instruction(self) -> str:
        """Get instruction for current challenge"""
        if self.current_challenge:
            return self.current_challenge.instruction
        return "No active challenge"
    
    def get_remaining_time(self) -> float:
        """Get remaining time for current challenge"""
        if self.current_challenge:
            return self.current_challenge.get_remaining_time(time.time())
        return 0.0
    
    def get_progress(self) -> Dict:
        """Get session progress information"""
        return self.challenge_engine.get_session_progress()
    
    def is_session_active(self) -> bool:
        """Check if verification session is active"""
        return self.session_active
    
    def is_showing_transition(self) -> bool:
        """Check if we're showing a challenge transition notification"""
        if self.challenge_completed_at == 0.0:
            return False
        elapsed = time.time() - self.challenge_completed_at
        return elapsed < self.transition_duration
    
    def get_completed_challenge_name(self) -> str:
        """Get the name of just-completed challenge for notification"""
        if self.last_completed_challenge:
            return self.last_completed_challenge.instruction
        return ""
    
    def get_all_challenges(self) -> list:
        """Get list of all challenges in the session"""
        return self.challenge_engine.challenges
    
    def abort_session(self):
        """Abort current verification session"""
        self.session_active = False
        self.state_machine.state = VerificationState.SESSION_FAILED
        self.current_challenge = None
    
    def reset(self):
        """Reset detector for new session"""
        self.challenge_engine.reset()
        self.state_machine.reset_for_new_challenge()
        self.state_machine.state = VerificationState.IDLE
        self.current_challenge = None
        self.session_active = False
    
    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, 'landmark_detector'):
            self.landmark_detector.release()


def create_detector(config: Optional[RuleBasedConfig] = None) -> ActiveLivenessDetector:
    """
    Factory function to create liveness detector
    
    Args:
        config: Configuration object
        
    Returns:
        Initialized ActiveLivenessDetector
    """
    return ActiveLivenessDetector(config)
