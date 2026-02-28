"""
Demo script for real-time liveness detection
Demonstrates the complete pipeline with webcam
"""

import cv2
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import get_inference_config
from src.liveness.rule_based.active_liveness import create_detector
from src.utils.video_capture import VideoCapture, draw_face_bbox
from src.utils.visualization import create_visualizer


def main():
    """Run real-time liveness detection demo"""
    
    print("="*60)
    print("Face Liveness Detection - Real-Time Demo")
    print("="*60)
    
    # Load configuration
    config = get_inference_config()
    
    # Initialize components
    print("\n[1/2] Initializing rule-based liveness detector...")
    rule_detector = create_detector(config.rule_based)
    print("  ✓ Challenge-response liveness detection active")
    
    print("[2/2] Initializing camera...")
    try:
        camera = VideoCapture(
            camera_index=config.rule_based.camera_index,
            width=config.rule_based.frame_width,
            height=config.rule_based.frame_height,
            fps=config.rule_based.fps
        )
        print("  ✓ Camera initialized successfully")
    except Exception as e:
        print(f"  ✗ Failed to initialize camera: {e}")
        return
    
    # Initialize visualizer
    visualizer = create_visualizer()
    
    print("\n" + "="*60)
    print("Starting liveness detection...")
    print("Instructions:")
    print("  - Press 's' to START verification")
    print("  - Press 'r' to RESET")
    print("  - Press 'q' to QUIT")
    print("="*60 + "\n")
    
    # Main loop
    verification_started = False
    result_display_frames = 0
    final_result = None
    
    while True:
        # Read frame
        ret, frame = camera.read()
        if not ret:
            print("Failed to read frame from camera")
            break
        
        # Create display frame
        display_frame = frame.copy()
        
        # Handle verification
        if verification_started and result_display_frames == 0:
            # Always process frame (even during transition) to build buffers/baseline
            signals, state = rule_detector.process_frame(frame)
            
            # DEBUG: Print detected signals to console
            if signals:
                print(f"\rEAR: {signals.ear_avg:.3f} | MAR: {signals.mar:.3f} | " + 
                      f"Yaw: {signals.head_yaw:.1f}° | Pitch: {signals.head_pitch:.1f}° | " +
                      f"State: {state.name}", end='', flush=True)
            
            # Check if we're showing challenge transition notification
            if rule_detector.is_showing_transition():
                # Show big SUCCESS notification OVER the processed frame
                challenge_name = rule_detector.get_completed_challenge_name()
                display_frame = visualizer.draw_challenge_success(display_frame, challenge_name)
            
            # ALWAYS show challenge scores (on all frames during session)
            challenges = rule_detector.get_all_challenges()
            if challenges:
                display_frame = visualizer.draw_challenge_scores(display_frame, challenges)
            
            # Check if session is still active
            if rule_detector.is_session_active():
                # Get current challenge (only show if not in transition)
                current_challenge = rule_detector.current_challenge
                
                if current_challenge and not rule_detector.is_showing_transition():
                    # Draw challenge instruction
                    remaining_time = rule_detector.get_remaining_time()
                    display_frame = visualizer.draw_challenge_instruction(
                        display_frame, current_challenge, remaining_time
                    )
                
                # Draw state info (always show)
                if not rule_detector.is_showing_transition():
                    progress = rule_detector.get_progress()
                    display_frame = visualizer.draw_state_info(
                        display_frame, state, progress
                    )
                
                    # DEBUG: Draw signal values on screen
                    if signals:
                        y_offset = 60
                        cv2.putText(display_frame, f"EAR: {signals.ear_avg:.3f} (close<0.25)", 
                                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                        cv2.putText(display_frame, f"MAR: {signals.mar:.3f} (open mouth/smile)", 
                                   (10, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                        cv2.putText(display_frame, f"Yaw: {signals.head_yaw:+.1f} (<-15=L, >+15=R)", 
                                   (10, y_offset + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                        cv2.putText(display_frame, f"Pitch: {signals.head_pitch:+.1f} (>+12=UP, <-12=DOWN)", 
                                   (10, y_offset + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                # Draw face bbox if detected
                if signals:
                    # Get bbox from detector (simplified - you'd get this from landmarks)
                    h, w = frame.shape[:2]
                    bbox = (w//4, h//4, w//2, h//2)  # Placeholder
                    display_frame = draw_face_bbox(
                        display_frame, bbox, 
                        visualizer.COLOR_SUCCESS, 2
                    )
            else:
                # Session complete - get result
                final_result = rule_detector.get_result()
                
                # Display result for 3 seconds (90 frames at 30fps)
                result_display_frames = 90
                verification_started = False
        
        # Display final result
        if result_display_frames > 0:
            display_frame = visualizer.draw_result_overlay(
                display_frame, final_result
            )
            
            # Also show challenge scores on result screen
            challenges = rule_detector.get_all_challenges()
            if challenges:
                display_frame = visualizer.draw_challenge_scores(display_frame, challenges)
            
            result_display_frames -= 1
            
            if result_display_frames == 0:
                # Reset for next verification
                rule_detector.reset()
                final_result = None
        
        # Draw FPS
        fps = camera.get_fps()
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show instructions when idle
        if not verification_started and result_display_frames == 0:
            instruction = "Press 'S' to start verification"
            text_size = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
            h, w = frame.shape[:2]
            text_x = (w - text_size[0]) // 2
            text_y = h - 50
            
            cv2.putText(display_frame, instruction, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Liveness Detection', display_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s') and not verification_started and result_display_frames == 0:
            # Start verification
            verification_started = True
            rule_detector.start_verification()
            print("\n→ Verification started!")
        elif key == ord('r'):
            # Reset
            rule_detector.reset()
            verification_started = False
            result_display_frames = 0
            final_result = None
            print("\n→ System reset")
    
    # Cleanup
    camera.release()
    cv2.destroyAllWindows()
    print("\nDemo ended. Goodbye!")


if __name__ == "__main__":
    main()
