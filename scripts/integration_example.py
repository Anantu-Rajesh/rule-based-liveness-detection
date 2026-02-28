"""
Integration example: Liveness detection + Face recognition
Shows how to integrate liveness detection with existing face recognition system
"""

import cv2
import numpy as np
from typing import Optional, Tuple

from src.liveness.rule_based.active_liveness import create_detector
from src.liveness.cnn_antispoofing.inference import create_inference_engine
from src.liveness.fusion.decision_engine import create_fusion_engine
from src.config.config import get_inference_config


class LivenessFaceAuthSystem:
    """
    Integrated system combining liveness detection with face recognition
    
    Usage during SIGNUP:
        1. Run liveness detection
        2. If LIVE, capture face encoding
        3. Store in database
    
    Usage during LOGIN:
        1. (Optional) Quick liveness check
        2. Compare face with database
        3. Return authentication result
    """
    
    def __init__(self, 
                 use_cnn: bool = True,
                 model_path: Optional[str] = None,
                 face_recognition_system = None):
        """
        Initialize integrated system
        
        Args:
            use_cnn: Whether to use CNN anti-spoofing
            model_path: Path to CNN model
            face_recognition_system: Your existing face recognition system
        """
        config = get_inference_config()
        
        # Initialize liveness detectors
        self.rule_detector = create_detector(config.rule_based)
        
        self.cnn_detector = None
        if use_cnn and model_path:
            try:
                self.cnn_detector = create_inference_engine(
                    model_path, 
                    config.cnn_antispoof
                )
            except Exception as e:
                print(f"Warning: CNN not loaded: {e}")
        
        self.fusion_engine = create_fusion_engine(config.fusion)
        
        # Your face recognition system
        self.face_recognition = face_recognition_system
        
    def signup_with_liveness(self, user_id: str, camera_index: int = 0) -> Tuple[bool, str]:
        """
        Complete signup flow with liveness verification
        
        Args:
            user_id: User identifier
            camera_index: Camera device index
            
        Returns:
            (success, message) tuple
        """
        print(f"\n=== Signup: {user_id} ===")
        print("Starting liveness verification...")
        
        # Open camera
        cap = cv2.VideoCapture(camera_index)
        
        # Start liveness verification
        self.rule_detector.start_verification()
        
        verification_complete = False
        face_frame = None
        
        while not verification_complete:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame for liveness
            signals, state = self.rule_detector.process_frame(frame)
            
            # Display frame with instructions
            display_frame = frame.copy()
            
            if self.rule_detector.current_challenge:
                instruction = self.rule_detector.get_current_instruction()
                cv2.putText(display_frame, instruction, (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Signup - Liveness Verification', display_frame)
            
            # Check if verification complete
            if not self.rule_detector.is_session_active():
                verification_complete = True
                face_frame = frame.copy()
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return False, "Verification cancelled by user"
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Get liveness result
        rule_result = self.rule_detector.get_result()
        
        # Get CNN result if available
        cnn_result = None
        if self.cnn_detector and face_frame is not None:
            # Extract face region (simplified - you'd use proper face detection)
            h, w = face_frame.shape[:2]
            face_crop = face_frame[h//4:3*h//4, w//4:3*w//4]
            cnn_result = self.cnn_detector.predict(face_crop)
        
        # Fuse results
        final_result = self.fusion_engine.fuse(rule_result, cnn_result)
        
        if final_result.is_live:
            print(f"✓ Liveness verified (confidence: {final_result.confidence:.2%})")
            
            # NOW proceed with face enrollment
            if self.face_recognition and face_frame is not None:
                try:
                    # Extract face encoding using your system
                    # encoding = self.face_recognition.encode_face(face_frame)
                    # self.face_recognition.save_user(user_id, encoding)
                    
                    print(f"✓ Face enrolled for user: {user_id}")
                    return True, "Signup successful"
                except Exception as e:
                    return False, f"Face enrollment failed: {e}"
            else:
                print("⚠ Face recognition system not available")
                return True, "Liveness verified (face enrollment skipped)"
        else:
            print(f"✗ Liveness verification failed")
            print(f"  Reason: {final_result.status_message}")
            return False, "Liveness verification failed"
    
    def login_with_liveness(self, camera_index: int = 0, quick_check: bool = True) -> Tuple[bool, Optional[str], str]:
        """
        Login flow with optional liveness check
        
        Args:
            camera_index: Camera device index
            quick_check: If True, use reduced liveness challenges
            
        Returns:
            (success, user_id, message) tuple
        """
        print("\n=== Login ===")
        
        # For login, you may want lighter liveness checks
        # or rely primarily on face recognition
        
        # Option 1: Skip liveness, just do face recognition
        # Option 2: Quick single-challenge liveness
        # Option 3: Full liveness like signup
        
        cap = cv2.VideoCapture(camera_index)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return False, None, "Failed to capture frame"
        
        if self.face_recognition:
            # Your face recognition logic
            # user_id = self.face_recognition.identify(frame)
            # confidence = self.face_recognition.get_confidence()
            
            # For demo:
            user_id = "unknown"
            
            if user_id != "unknown":
                return True, user_id, "Login successful"
            else:
                return False, None, "Face not recognized"
        else:
            return False, None, "Face recognition system not available"
    
    def reset(self):
        """Reset the liveness detector"""
        self.rule_detector.reset()


def example_usage():
    """Example of how to use the integrated system"""
    
    # Initialize system
    system = LivenessFaceAuthSystem(
        use_cnn=False,  # Set True if CNN model is trained
        model_path=None,
        face_recognition_system=None  # Pass your face recognition system
    )
    
    # Signup flow
    print("\n" + "="*60)
    print("EXAMPLE 1: User Signup with Liveness")
    print("="*60)
    
    success, message = system.signup_with_liveness(
        user_id="user123",
        camera_index=0
    )
    
    print(f"\nResult: {message}")
    
    # Login flow
    print("\n" + "="*60)
    print("EXAMPLE 2: User Login")
    print("="*60)
    
    success, user_id, message = system.login_with_liveness(
        camera_index=0,
        quick_check=True
    )
    
    print(f"\nResult: {message}")
    if user_id:
        print(f"Identified user: {user_id}")


if __name__ == "__main__":
    example_usage()
