"""
Challenge-Response Engine for Active Liveness Detection
Generates randomized challenges and validates user responses
"""

import random
import time
from enum import Enum
from typing import List, Optional, Dict
from dataclasses import dataclass


class ChallengeType(Enum):
    """Types of liveness challenges"""
    BLINK = "blink"
    SMILE = "smile"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    TURN_UP = "turn_up"


@dataclass
class Challenge:
    """Represents a single liveness challenge"""
    challenge_type: ChallengeType
    instruction: str
    timeout: float
    start_time: float
    expected_response: str
    completed: bool = False
    success: bool = False
    confidence: float = 0.0
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def is_expired(self, current_time: float) -> bool:
        """Check if challenge has expired"""
        return (current_time - self.start_time) > self.timeout
    
    def get_remaining_time(self, current_time: float) -> float:
        """Get remaining time for challenge"""
        elapsed = current_time - self.start_time
        return max(0, self.timeout - elapsed)


class ChallengeEngine:
    """
    Generates and manages randomized liveness challenges
    Implements challenge-response protocol for anti-spoofing
    """
    
    # Challenge instructions for user
    INSTRUCTIONS = {
        ChallengeType.BLINK: "Please blink your eyes",
        ChallengeType.SMILE: "Please smile",
        ChallengeType.TURN_LEFT: "Please turn your head left",
        ChallengeType.TURN_RIGHT: "Please turn your head right",
        ChallengeType.TURN_UP: "Please look up",
        # TURN_DOWN removed - not working reliably with current head pose estimation
    }
    
    # Challenge weights for random selection (higher = more likely)
    CHALLENGE_WEIGHTS = {
        ChallengeType.BLINK: 0.40,  # Increased
        ChallengeType.SMILE: 0.30,  # Increased
        ChallengeType.TURN_LEFT: 0.15,  # Increased
        ChallengeType.TURN_RIGHT: 0.15,  # Increased
        ChallengeType.TURN_UP: 0.00,  # Disabled for now (can re-enable if needed)
        # TURN_DOWN: 0.00,  # Removed
    }
    
    def __init__(self,
                 min_challenges: int = 2,
                 max_challenges: int = 3,
                 challenge_timeout: float = 8.0,
                 total_timeout: float = 30.0,
                 randomize: bool = True,
                 seed: Optional[int] = None):
        """
        Initialize challenge engine
        
        Args:
            min_challenges: Minimum number of challenges
            max_challenges: Maximum number of challenges
            challenge_timeout: Timeout per challenge (seconds)
            total_timeout: Total verification timeout (seconds)
            randomize: Whether to randomize challenge order
            seed: Random seed for reproducibility
        """
        self.min_challenges = min_challenges
        self.max_challenges = max_challenges
        self.challenge_timeout = challenge_timeout
        self.total_timeout = total_timeout
        self.randomize = randomize
        
        if seed is not None:
            random.seed(seed)
        
        self.challenges: List[Challenge] = []
        self.current_challenge_idx: int = 0
        self.session_start_time: Optional[float] = None
        self.session_completed: bool = False
        
    def generate_challenge_sequence(self) -> List[Challenge]:
        """
        Generate a randomized sequence of challenges
        
        Returns:
            List of Challenge objects
        """
        # Determine number of challenges
        num_challenges = random.randint(self.min_challenges, self.max_challenges)
        
        # Select challenge types
        if self.randomize:
            challenge_types = self._select_random_challenges(num_challenges)
        else:
            # Default sequence for testing
            challenge_types = [
                ChallengeType.BLINK,
                ChallengeType.SMILE,
                ChallengeType.TURN_LEFT
            ][:num_challenges]
        
        # Create challenge objects
        challenges = []
        for i, ctype in enumerate(challenge_types):
            challenge = Challenge(
                challenge_type=ctype,
                instruction=self.INSTRUCTIONS[ctype],
                timeout=self.challenge_timeout,
                start_time=0.0,  # Will be set when challenge becomes active
                expected_response=ctype.value
            )
            challenges.append(challenge)
        
        return challenges
    
    def _select_random_challenges(self, num_challenges: int) -> List[ChallengeType]:
        """
        Select random challenges based on weights
        Ensures no consecutive duplicates
        
        Args:
            num_challenges: Number of challenges to select
            
        Returns:
            List of ChallengeType
        """
        challenge_types = list(self.CHALLENGE_WEIGHTS.keys())
        weights = list(self.CHALLENGE_WEIGHTS.values())
        
        selected = []
        for _ in range(num_challenges):
            # Filter out last challenge to avoid duplicates
            if selected:
                available_types = [ct for ct in challenge_types if ct != selected[-1]]
                available_weights = [
                    self.CHALLENGE_WEIGHTS[ct] 
                    for ct in available_types
                ]
            else:
                available_types = challenge_types
                available_weights = weights
            
            # Normalize weights
            total_weight = sum(available_weights)
            normalized_weights = [w / total_weight for w in available_weights]
            
            # Select challenge
            chosen = random.choices(available_types, weights=normalized_weights, k=1)[0]
            selected.append(chosen)
        
        return selected
    
    def start_session(self) -> Challenge:
        """
        Start a new liveness verification session
        
        Returns:
            First challenge in the sequence
        """
        self.challenges = self.generate_challenge_sequence()
        self.current_challenge_idx = 0
        self.session_start_time = time.time()
        self.session_completed = False
        
        # Activate first challenge
        current_challenge = self.challenges[0]
        current_challenge.start_time = self.session_start_time
        
        return current_challenge
    
    def get_current_challenge(self) -> Optional[Challenge]:
        """Get the currently active challenge"""
        if self.current_challenge_idx < len(self.challenges):
            return self.challenges[self.current_challenge_idx]
        return None
    
    def advance_to_next_challenge(self) -> Optional[Challenge]:
        """
        Move to next challenge in sequence
        
        Returns:
            Next challenge, or None if no more challenges
        """
        self.current_challenge_idx += 1
        
        if self.current_challenge_idx < len(self.challenges):
            next_challenge = self.challenges[self.current_challenge_idx]
            next_challenge.start_time = time.time()
            return next_challenge
        else:
            self.session_completed = True
            return None
    
    def is_session_expired(self) -> bool:
        """Check if the entire session has expired"""
        if self.session_start_time is None:
            return False
        
        elapsed = time.time() - self.session_start_time
        return elapsed > self.total_timeout
    
    def get_session_progress(self) -> Dict:
        """
        Get current session progress information
        
        Returns:
            Dictionary with progress metrics
        """
        total_challenges = len(self.challenges)
        completed_challenges = sum(1 for c in self.challenges if c.completed)
        successful_challenges = sum(1 for c in self.challenges if c.success)
        
        current_time = time.time()
        elapsed_time = 0.0
        remaining_time = self.total_timeout
        
        if self.session_start_time:
            elapsed_time = current_time - self.session_start_time
            remaining_time = max(0, self.total_timeout - elapsed_time)
        
        return {
            'total_challenges': total_challenges,
            'completed_challenges': completed_challenges,
            'successful_challenges': successful_challenges,
            'current_challenge_idx': self.current_challenge_idx,
            'elapsed_time': elapsed_time,
            'remaining_time': remaining_time,
            'session_completed': self.session_completed,
            'session_expired': self.is_session_expired()
        }
    
    def mark_challenge_success(self, confidence: float = 1.0, metadata: Dict = None):
        """
        Mark current challenge as successful
        
        Args:
            confidence: Confidence score (0-1)
            metadata: Additional metadata about the response
        """
        current_challenge = self.get_current_challenge()
        if current_challenge:
            print(f"\n[MARK SUCCESS] Marking challenge #{self.current_challenge_idx + 1} as SUCCESSFUL")
            print(f"[MARK SUCCESS] Challenge type: {current_challenge.challenge_type.value}")
            print(f"[MARK SUCCESS] Confidence: {confidence:.2%}")
            print(f"[MARK SUCCESS] Metadata: {metadata}")
            
            current_challenge.completed = True
            current_challenge.success = True
            current_challenge.confidence = confidence
            if metadata:
                current_challenge.metadata.update(metadata)
            
            # VERIFY IT WAS SET
            print(f"[MARK SUCCESS] VERIFIED: completed={current_challenge.completed}, success={current_challenge.success}, confidence={current_challenge.confidence}")
            
            # Print current tally
            successful = sum(1 for c in self.challenges if c.success)
            print(f"[MARK SUCCESS] Current tally: {successful}/{len(self.challenges)} challenges successful")
    
    def mark_challenge_failure(self, reason: str = "timeout"):
        """
        Mark current challenge as failed
        
        Args:
            reason: Reason for failure
        """
        current_challenge = self.get_current_challenge()
        if current_challenge:
            print(f"\n[MARK FAILURE] Marking challenge #{self.current_challenge_idx + 1} as FAILED")
            print(f"[MARK FAILURE] Challenge type: {current_challenge.challenge_type.value}")
            print(f"[MARK FAILURE] Reason: {reason}")
            
            current_challenge.completed = True
            current_challenge.success = False
            current_challenge.confidence = 0.0
            current_challenge.metadata['failure_reason'] = reason
            
            # Print current tally
            successful = sum(1 for c in self.challenges if c.success)
            print(f"[MARK FAILURE] Current tally: {successful}/{len(self.challenges)} challenges successful")
    
    def get_session_summary(self) -> Dict:
        """
        Get summary of completed session
        
        Returns:
            Dictionary with session results
        """
        progress = self.get_session_progress()
        
        # DEBUG: Print all challenges and their status
        print(f"\n{'='*60}")
        print(f"[SESSION SUMMARY] Calculating final result...")
        print(f"[SESSION SUMMARY] Total challenges: {len(self.challenges)}")
        for i, c in enumerate(self.challenges):
            print(f"  Challenge {i+1}: {c.challenge_type.value:12s} - completed={c.completed}, success={c.success}, confidence={c.confidence:.2%}")
        
        # Calculate overall confidence
        successful_challenges = [c for c in self.challenges if c.success]
        print(f"[SESSION SUMMARY] Successful challenges: {len(successful_challenges)}/{len(self.challenges)}")
        
        if successful_challenges:
            avg_confidence = sum(c.confidence for c in successful_challenges) / len(successful_challenges)
        else:
            avg_confidence = 0.0
        
        print(f"[SESSION SUMMARY] Average confidence: {avg_confidence:.2%}")
        
        # Determine if session passed
        min_successful = max(1, self.min_challenges)
        
        print(f"\n[SESSION SUMMARY] === PASS/FAIL CALCULATION ===")
        print(f"[SESSION SUMMARY] progress['successful_challenges'] = {progress['successful_challenges']}")
        print(f"[SESSION SUMMARY] self.min_challenges = {self.min_challenges}")
        print(f"[SESSION SUMMARY] min_successful = {min_successful}")
        print(f"[SESSION SUMMARY] Check 1: {progress['successful_challenges']} >= {min_successful} = {progress['successful_challenges'] >= min_successful}")
        print(f"[SESSION SUMMARY] progress['session_expired'] = {progress['session_expired']}")
        print(f"[SESSION SUMMARY] Check 2: not session_expired = {not progress['session_expired']}")
        
        session_passed = (
            progress['successful_challenges'] >= min_successful and
            not progress['session_expired']
        )
        
        print(f"[SESSION SUMMARY] FINAL: session_passed = {session_passed}")
        print(f"[SESSION SUMMARY] Session expired: {progress['session_expired']}")
        print(f"{'='*60}\n")
        
        return {
            'session_passed': session_passed,
            'total_challenges': progress['total_challenges'],
            'successful_challenges': progress['successful_challenges'],
            'failed_challenges': progress['completed_challenges'] - progress['successful_challenges'],
            'average_confidence': avg_confidence,
            'total_time': progress['elapsed_time'],
            'challenges': [
                {
                    'type': c.challenge_type.value,
                    'instruction': c.instruction,
                    'success': c.success,
                    'confidence': c.confidence,
                    'metadata': c.metadata
                }
                for c in self.challenges
            ]
        }
    
    def reset(self):
        """Reset the challenge engine"""
        self.challenges = []
        self.current_challenge_idx = 0
        self.session_start_time = None
        self.session_completed = False
