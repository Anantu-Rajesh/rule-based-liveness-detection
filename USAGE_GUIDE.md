# Liveness Detection - Usage Guide

## Quick Start

Run the demo:
```powershell
& 'C:/Users/deepa rajesh/OneDrive/Desktop/liveness detection/.venv/Scripts/python.exe' scripts/demo.py
```

## Control Keys
- **'S'** - Start verification
- **'R'** - Reset 
- **'Q'** - Quit

## Understanding Detection Values

### On-screen Display:
- **EAR** (Eye Aspect Ratio): Lower value = eyes more closed
  - **Target**: < 0.25 for blink detection
  - Normal open eyes: 0.25-0.35
  - Closed eyes: 0.10-0.20

- **MAR** (Mouth Aspect Ratio): Higher value = wider mouth opening
  - **Target**: > 0.35 for smile detection
  - Normal: 0.20-0.30
  - Smile: 0.35-0.60

- **Yaw** (Head turn left/right): Negative = left, Positive = right
  - **Target**: > 15° or < -15°
  - Turn left: < -15°
  - Turn right: > 15°

- **Pitch** (Head tilt up/down): Negative = up, Positive = down
  - **Target**: > 12° or < -12°
  - Look up: < -12°
  - Look down: > 12°

## Tips for Better Detection

### For BLINK Challenge:
- **Close eyes fully** for 1 second
- Make sure EAR drops below 0.25
- Open eyes again

### For SMILE Challenge:
- **Smile widely** showing teeth
- Hold for 1-2 seconds
- Make sure MAR goes above 0.35

### For HEAD TURN Challenges:
- **Turn slowly** and hold position
- Don't jerk your head
- Hold the position for 2-3 seconds
- Look at the angle values to guide you

## Troubleshooting

**"No face detected"**
- Ensure good lighting
- Position face centered in frame
- Stay 1-2 feet from camera

**"Blink not detected"**
- Close eyes **completely** (EAR should drop to ~0.15)
- Hold closed for 1 second
- Watch the EAR value on screen

**"Smile not detected"**
- **Smile wider** with visible teeth
- MAR should go above 0.35
- Hold smile for 2 seconds

**"Head turn not detected"**
- Turn **further** - angles should exceed 15°
- Turn **slowly** and **hold** position
- Keep face visible to camera

## System Requirements

- Python 3.13
- Webcam
- Good lighting (not too dark/bright)
- Solid color background recommended

## Adjusted Detection Parameters

The system has been tuned for easier detection:
- ✓ More lenient thresholds
- ✓ Less consecutive frames required  
- ✓ More time per challenge (10 seconds)
- ✓ Lower overall pass threshold (65% confidence)

You should now be able to pass verification more easily!
