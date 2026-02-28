"""
State Machine for Liveness Verification
Tracks user actions and validates challenge responses
"""

import time
from enum import Enum
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from collections import deque

from .signal_extractor import LivenessSignals
from .challenge_engine import Challenge, ChallengeType


class VerificationState(Enum):
    """States in the liveness verification process"""
    IDLE = "idle"
    WAITING_FOR_FACE = "waiting_for_face"
    CHALLENGE_ACTIVE = "challenge_active"
    CHALLENGE_RESPONDING = "challenge_responding"
    CHALLENGE_VALIDATING = "challenge_validating"
    CHALLENGE_SUCCESS = "challenge_success"
    CHALLENGE_FAILED = "challenge_failed"
    SESSION_COMPLETE = "session_complete"
    SESSION_FAILED = "session_failed"


@dataclass
class ActionHistory:
    """Tracks history of detected actions for validation"""
    blink_count: int = 0
    smile_detected: bool = False
    head_turns: List[str] = field(default_factory=list)
    last_action_time: float = 0.0
    
    # Temporal buffers for consecutive frame detection
    blink_buffer: deque = field(default_factory=lambda: deque(maxlen=30))
    smile_buffer: deque = field(default_factory=lambda: deque(maxlen=30))
    head_turn_buffer: deque = field(default_factory=lambda: deque(maxlen=30))
    
    def reset(self):
        """Reset action history"""
        self.blink_count = 0
        self.smile_detected = False
        self.head_turns = []
        self.last_action_time = 0.0
        self.blink_buffer.clear()
        self.smile_buffer.clear()
        self.head_turn_buffer.clear()


class LivenessStateMachine:
    """
    State machine for managing liveness verification flow
    Validates challenge responses using temporal consistency
    """
    
    def __init__(self,
                 ear_threshold: float = 0.21,
                 mar_threshold: float = 0.5,
                 yaw_threshold: float = 20.0,
                 pitch_threshold: float = 15.0,
                 ear_consec_frames: int = 2,
                 mar_consec_frames: int = 5,
                 head_consec_frames: int = 10):
        """
        Initialize state machine
        
        Args:
            ear_threshold: EAR threshold for blink detection
            mar_threshold: MAR threshold for smile detection
            yaw_threshold: Yaw threshold for head turn detection
            pitch_threshold: Pitch threshold for head turn detection
            ear_consec_frames: Consecutive frames needed for blink
            mar_consec_frames: Consecutive frames needed for smile
            head_consec_frames: Consecutive frames needed for head turn
        """
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        
        self.ear_consec_frames = ear_consec_frames
        self.mar_consec_frames = mar_consec_frames
        self.head_consec_frames = head_consec_frames
        
        self.state = VerificationState.IDLE
        self.action_history = ActionHistory()
        
        # Blink detection state
        self.blink_counter = 0
        self.eye_closed = False
        
        # Smile detection - track baseline MAR
        self.baseline_mar = 0.20  # Will be updated dynamically
        self.mar_readings = []
        
    def update(self, signals: Optional[LivenessSignals], 
               current_challenge: Optional[Challenge]) -> VerificationState:
        """
        Update state machine with new signals
        
        Args:
            signals: Current liveness signals (None if no face detected)
            current_challenge: Active challenge
            
        Returns:
            Updated verification state
        """
        # Handle no face detection
        if signals is None:
            if self.state not in [VerificationState.IDLE, VerificationState.SESSION_COMPLETE,
                                 VerificationState.SESSION_FAILED]:
                self.state = VerificationState.WAITING_FOR_FACE
            return self.state
        
        # Face detected - process based on current state
        if self.state == VerificationState.IDLE:
            self.state = VerificationState.CHALLENGE_ACTIVE
            
        elif self.state == VerificationState.WAITING_FOR_FACE:
            self.state = VerificationState.CHALLENGE_ACTIVE
            
        elif self.state == VerificationState.CHALLENGE_ACTIVE:
            # Start processing challenge
            if current_challenge:
                self._process_challenge(signals, current_challenge)
        
        # Don't process if already succeeded/failed
        elif self.state in [VerificationState.CHALLENGE_SUCCESS, VerificationState.CHALLENGE_FAILED]:
            pass  # Wait for reset
        
        return self.state
    
    def _process_challenge(self, signals: LivenessSignals, challenge: Challenge):
        """
        Process signals for current challenge
        
        Args:
            signals: Current liveness signals
            challenge: Active challenge
        """
        challenge_type = challenge.challenge_type
        
        # Debug every 30 frames
        if len(self.action_history.blink_buffer) % 30 == 0 and challenge_type != ChallengeType.BLINK:
            print(f"\n[PROCESS] Challenge: {challenge_type.value}, State: {self.state.name}")
        
        if challenge_type == ChallengeType.BLINK:
            self._process_blink_challenge(signals, challenge)
            
        elif challenge_type == ChallengeType.SMILE:
            self._process_smile_challenge(signals, challenge)
            
        elif challenge_type in [ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT,
                               ChallengeType.TURN_UP]:
            self._process_head_turn_challenge(signals, challenge)
    
    def _process_blink_challenge(self, signals: LivenessSignals, challenge: Challenge):
        """Process blink detection for challenge - SIMPLIFIED LOGIC"""
        ear = signals.ear_avg
        
        # STRICT CHECK: Only process if this is actually a blink challenge
        if challenge.challenge_type != ChallengeType.BLINK:
            return
        
        # CRITICAL: Ignore blink detection if head is moving
        # Head movement causes false blink detections due to landmark shifts
        yaw = signals.head_yaw
        pitch = signals.head_pitch
        head_moving = abs(yaw) > 10 or abs(pitch) > 10
        
        if head_moving:
            # Don't process blinks during head movement - too unreliable
            # IMPORTANT: Reset eye_closed state to prevent false blink on return to neutral
            self.eye_closed = False
            return
        
        # Add to buffer
        self.action_history.blink_buffer.append(ear < self.ear_threshold)
        
        # DEBUG: Print periodically
        if len(self.action_history.blink_buffer) % 30 == 0:
            print(f"[BLINK] EAR={ear:.3f}, threshold={self.ear_threshold:.3f}, closed={ear < self.ear_threshold}")
        
        # Detect blink (eye closed -> eye open transition)
        if ear < self.ear_threshold:
            # Eyes are closed
            if not self.eye_closed:
                self.eye_closed = True
                # DEBUG
                print(f"\n[BLINK] Eyes closed detected! EAR={ear:.3f}")
        else:
            # Eyes are open
            if self.eye_closed:
                # Just opened - blink detected!
                self.blink_counter += 1
                self.action_history.blink_count += 1
                self.action_history.last_action_time = signals.timestamp
                print(f"\n[BLINK] Blink #{self.blink_counter} detected! EAR={ear:.3f}")
                
                # Challenge success
                if self.blink_counter >= 1:
                    print(f"\n{'='*60}")
                    print(f"[BLINK SUCCESS] ✓ Challenge SUCCESS!")
                    print(f"[BLINK SUCCESS] Current challenge type: {challenge.challenge_type.value}")
                    print(f"[BLINK SUCCESS] Blink counter: {self.blink_counter}")
                    print(f"[BLINK SUCCESS] State before: {self.state.name}")
                    self.state = VerificationState.CHALLENGE_SUCCESS
                    print(f"[BLINK SUCCESS] State after: {self.state.name}")
                    print(f"{'='*60}\n")
                    self._reset_detection_state()
                    
                self.eye_closed = False
    
    def _process_smile_challenge(self, signals: LivenessSignals, challenge: Challenge):
        """Process smile detection - USES RELATIVE INCREASE"""
        mar = signals.mar
        
        # STRICT CHECK: Only process if this is actually a smile challenge
        if challenge.challenge_type != ChallengeType.SMILE:
            return
        
        # CRITICAL: Ignore smile detection if head is moving significantly
        # Head movement can affect mouth landmark positions
        yaw = signals.head_yaw
        pitch = signals.head_pitch
        head_moving = abs(yaw) > 12 or abs(pitch) > 12
        
        if head_moving:
            # Don't process smiles during significant head movement
            return
        
        # Build baseline from first few frames (60 frames = 2 seconds)
        # Use MINIMUM values to avoid polluted baseline from previous smiling
        if len(self.mar_readings) < 60:
            self.mar_readings.append(mar)
            if len(self.mar_readings) == 60:
                # Use minimum value as baseline to handle residual smiling
                self.baseline_mar = min(self.mar_readings)
                print(f"\n[SMILE] ✓ Baseline MAR set to: {self.baseline_mar:.3f} (min of {len(self.mar_readings)} samples)")
            elif len(self.mar_readings) % 20 == 0:
                # Show progress
                print(f"[SMILE] Building baseline... {len(self.mar_readings)}/60 frames (current MAR: {mar:.3f})")
            return  # Don't process until baseline is ready
        
        # Calculate relative increase from baseline
        mar_increase = mar - self.baseline_mar
        
        # DEBUG: Print every 10 frames
        if len(self.action_history.smile_buffer) % 10 == 0:
            print(f"[SMILE] MAR={mar:.3f}, baseline={self.baseline_mar:.3f}, increase={mar_increase:.3f} (need >0.05)")
        
        # Detect smile as 0.05 increase from baseline (very lenient!)
        is_smiling = mar_increase > 0.05  # Just 0.05 increase!
        self.action_history.smile_buffer.append(is_smiling)
        
        # Check for consecutive smiling frames (relaxed - only need majority)
        recent_smiles = list(self.action_history.smile_buffer)[-self.mar_consec_frames:]
        
        if len(recent_smiles) >= self.mar_consec_frames:
            # Count how many frames had smile
            smile_count = sum(recent_smiles)
            # Need at least 2 out of 3 frames
            if smile_count >= 2:
                if not self.action_history.smile_detected:
                    self.action_history.smile_detected = True
                    self.action_history.last_action_time = signals.timestamp
                    print(f"\n{'='*60}")
                    print(f"[SMILE SUCCESS] ✓ Smile detected!")
                    print(f"[SMILE SUCCESS] Current challenge type: {challenge.challenge_type.value}")
                    print(f"[SMILE SUCCESS] MAR={mar:.3f}, increase={mar_increase:.3f} from baseline {self.baseline_mar:.3f}")
                    print(f"[SMILE SUCCESS] State before: {self.state.name}")
                    
                    # Challenge success
                    self.state = VerificationState.CHALLENGE_SUCCESS
                    print(f"[SMILE SUCCESS] State after: {self.state.name}")
                    print(f"{'='*60}\n")
                    self._reset_detection_state()
    
    def _process_head_turn_challenge(self, signals: LivenessSignals, challenge: Challenge):
        """Process head turn detection for challenge"""
        yaw = signals.head_yaw
        pitch = signals.head_pitch
        
        # STRICT CHECK: Only process if this is actually a head turn challenge
        if challenge.challenge_type not in [ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT, ChallengeType.TURN_UP]:
            return
        
        # Determine current head direction
        # CORRECTED: negative yaw = left turn, positive yaw = right turn
        direction = None
        
        # Filter out ±90° glitch values (these are clamped errors from pose estimation)
        is_glitch = (abs(abs(yaw) - 90.0) < 1.0)  # Within 1° of ±90
        
        if not is_glitch and abs(yaw) > self.yaw_threshold:
            direction = 'left' if yaw < 0 else 'right'  # FIXED mapping
        elif abs(pitch) > self.pitch_threshold:
            direction = 'up' if pitch > 0 else 'down'
        
        # DEBUG: Print continuously for head turn challenges
        expected_dir = challenge.challenge_type.value.split('_')[1].lower()
        print(f"\r[HEAD] Yaw={yaw:+6.1f}° Pitch={pitch:+6.1f}° -> '{direction or 'neutral':>6s}' (need '{expected_dir}')", end='', flush=True)
        
        # Add to buffer
        self.action_history.head_turn_buffer.append(direction)
        
        # Expected direction based on challenge type
        expected_direction = None
        if challenge.challenge_type == ChallengeType.TURN_LEFT:
            expected_direction = 'left'
        elif challenge.challenge_type == ChallengeType.TURN_RIGHT:
            expected_direction = 'right'
        elif challenge.challenge_type == ChallengeType.TURN_UP:
            expected_direction = 'up'
        # TURN_DOWN removed - not working reliably
        
        # Check for consecutive frames in expected direction (relaxed requirement)
        recent_turns = list(self.action_history.head_turn_buffer)[-self.head_consec_frames:]
        
        if len(recent_turns) >= self.head_consec_frames:
            # Count matching directions (relaxed - need majority, not all)
            matching_count = sum(1 for turn in recent_turns if turn == expected_direction)
            
            # DEBUG: Show what's in the buffer every 30 frames
            if len(self.action_history.head_turn_buffer) % 30 == 0:
                print(f"\n[HEAD DEBUG] Recent buffer: {recent_turns}")
                print(f"[HEAD DEBUG] Expected: '{expected_direction}', Matches: {matching_count}/{self.head_consec_frames}")
                print(f"[HEAD DEBUG] Direction counts: left={recent_turns.count('left')}, right={recent_turns.count('right')}, up={recent_turns.count('up')}, down={recent_turns.count('down')}, None={recent_turns.count(None)}")
            
            # Need at least 3 out of 5 frames
            if matching_count >= 3:
                if expected_direction not in self.action_history.head_turns:
                    self.action_history.head_turns.append(expected_direction)
                    self.action_history.last_action_time = signals.timestamp
                    print(f"\n{'='*60}")
                    print(f"[HEAD SUCCESS] ✓ ✓ ✓ Turn {expected_direction} DETECTED!")
                    print(f"[HEAD SUCCESS] Current challenge type: {challenge.challenge_type.value}")
                    print(f"[HEAD SUCCESS] Yaw={yaw:.1f}° Pitch={pitch:.1f}°")
                    print(f"[HEAD SUCCESS] Recent turns: {recent_turns}")
                    print(f"[HEAD SUCCESS] Direction counts: left={recent_turns.count('left')}, right={recent_turns.count('right')}, up={recent_turns.count('up')}, down={recent_turns.count('down')}, None={recent_turns.count(None)}")
                    print(f"[HEAD SUCCESS] Matches: {matching_count}/{self.head_consec_frames}")
                    print(f"[HEAD SUCCESS] head_turns list: {self.action_history.head_turns}")
                    print(f"[HEAD SUCCESS] State before: {self.state.name}")
                    
                    # Challenge success
                    self.state = VerificationState.CHALLENGE_SUCCESS
                    print(f"[HEAD SUCCESS] State after: {self.state.name}")
                    print(f"{'='*60}\n")
                    self._reset_detection_state()
                else:
                    print(f"\n[HEAD] Turn {expected_direction} already detected! Ignoring. (head_turns: {self.action_history.head_turns})")
            else:
                # Show when not enough matches (every 10 frames when buffer is full)
                if len(self.action_history.head_turn_buffer) % 10 == 0:
                    print(f"\n[HEAD DEBUG] Not enough matches: {matching_count}/{self.head_consec_frames} need 3+")
                    print(f"[HEAD DEBUG] Recent: {recent_turns}, Expected: '{expected_direction}'")
    
    def _reset_detection_state(self):
        """Reset internal detection counters for new challenge"""
        print("[DEBUG] ===== RESETTING DETECTION STATE =====")
        print(f"[DEBUG] Before: blink_counter={self.blink_counter}, eye_closed={self.eye_closed}, mar_readings={len(self.mar_readings)}")
        
        self.blink_counter = 0
        self.eye_closed = False
        self.mar_readings = []  # Reset MAR baseline for next smile challenge
        self.baseline_mar = 0.20
        
        print(f"[DEBUG] After: blink_counter={self.blink_counter}, eye_closed={self.eye_closed}, mar_readings={len(self.mar_readings)}")
        print("[DEBUG] ======================================")
    
    def reset_for_new_challenge(self):
        """Reset state for new challenge"""
        print("[DEBUG] ===== RESET FOR NEW CHALLENGE =====")
        print(f"[DEBUG] Before reset - State: {self.state.name}")
        print(f"[DEBUG] Before reset - Blinks: {self.action_history.blink_count}, Smiles: {self.action_history.smile_detected}, Turns: {self.action_history.head_turns}")
        print(f"[DEBUG] Before reset - Buffers: blink={len(self.action_history.blink_buffer)}, smile={len(self.action_history.smile_buffer)}, head={len(self.action_history.head_turn_buffer)}")
        
        self.state = VerificationState.CHALLENGE_ACTIVE
        self.action_history.reset()
        self._reset_detection_state()
        
        print(f"[DEBUG] After reset - State: {self.state.name}")
        print(f"[DEBUG] After reset - Blinks: {self.action_history.blink_count}, Smiles: {self.action_history.smile_detected}, Turns: {self.action_history.head_turns}")
        print(f"[ DEBUG] After reset - Buffers: blink={len(self.action_history.blink_buffer)}, smile={len(self.action_history.smile_buffer)}, head={len(self.action_history.head_turn_buffer)}")
        print("[DEBUG] =================================")
    
    def get_action_confidence(self, challenge: Challenge) -> float:
        """
        Calculate confidence score for completed challenge
        
        Args:
            challenge: Completed challenge
            
        Returns:
            Confidence score (0-1)
        """
        challenge_type = challenge.challenge_type
        base_confidence = 0.8
        
        if challenge_type == ChallengeType.BLINK:
            # Higher confidence for multiple blinks
            blink_bonus = min(0.2, self.action_history.blink_count * 0.1)
            return min(1.0, base_confidence + blink_bonus)
            
        elif challenge_type == ChallengeType.SMILE:
            # Confidence based on smile duration
            return base_confidence
            
        elif challenge_type in [ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT,
                               ChallengeType.TURN_UP]:
            # Confidence based on stable head turn
            return base_confidence
        
        return base_confidence
    
    def is_challenge_successful(self) -> bool:
        """Check if current challenge was successful"""
        return self.state == VerificationState.CHALLENGE_SUCCESS
    
    def is_challenge_failed(self) -> bool:
        """Check if current challenge failed"""
        return self.state == VerificationState.CHALLENGE_FAILED
    
    def get_state_description(self) -> str:
        """Get human-readable state description"""
        descriptions = {
            VerificationState.IDLE: "Ready to start",
            VerificationState.WAITING_FOR_FACE: "Please position your face in frame",
            VerificationState.CHALLENGE_ACTIVE: "Processing challenge",
            VerificationState.CHALLENGE_RESPONDING: "Action detected",
            VerificationState.CHALLENGE_VALIDATING: "Validating response",
            VerificationState.CHALLENGE_SUCCESS: "Challenge completed!",
            VerificationState.CHALLENGE_FAILED: "Challenge failed",
            VerificationState.SESSION_COMPLETE: "Verification complete",
            VerificationState.SESSION_FAILED: "Verification failed"
        }
        return descriptions.get(self.state, "Unknown state")
