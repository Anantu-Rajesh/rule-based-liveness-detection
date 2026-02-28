# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies (2 minutes)

```bash
cd "liveness detection"
pip install -r requirements.txt
```

**Required packages:**
- `mediapipe` - Face mesh detection
- `opencv-python` - Video processing
- `torch` & `torchvision` - Deep learning
- `efficientnet-pytorch` - CNN model
- `albumentations` - Data augmentation
- `numpy`, `scikit-learn`, `matplotlib` - Utils

---

### Step 2: Test Rule-Based Liveness (2 minutes)

The rule-based system works **immediately** without training!

```bash
python scripts/demo.py
```

**What to expect:**
1. Camera opens
2. Press `S` to start
3. Follow on-screen instructions (blink, smile, turn head)
4. See VERIFIED or FAILED result

**Demo controls:**
- `S` - Start verification
- `R` - Reset
- `Q` - Quit

---

### Step 3: Understanding the System (1 minute)

**Two-Layer Protection:**

1. **Rule-Based (PRIMARY)** - Active challenges
   - ✅ Works immediately
   - ✅ No training needed
   - ✅ Prevents replay attacks
   - Uses: MediaPipe + OpenCV

2. **CNN (SECONDARY)** - Spoof detection
   - ⚠️ Requires training with dataset
   - ✅ Detects visual artifacts
   - ✅ Complements rule-based
   - Uses: EfficientNet-B0

**Final Decision = Rule-Based PASS AND CNN PASS**

---

## 📊 Training CNN (Optional)

### Prerequisites

1. **Download CASIA-FASD Dataset**
   - Visit: http://www.cbsr.ia.ac.cn
   - Request access and download
   - Extract to: `data/datasets/CASIA-FASD/`

2. **Verify Structure**
   ```
   data/datasets/CASIA-FASD/
   ├── train_release/
   │   ├── 1/      # Live
   │   ├── 2/      # Warped photo
   │   ├── 3/      # Cut photo
   │   ├── 4/      # Video replay
   │   └── HR_1/   # Live HD
   └── test_release/
       └── (same)
   ```

### Train Model

```bash
python scripts/train_cnn.py
```

**Training time:** 2-4 hours (GPU) / 8-12 hours (CPU)

**What happens:**
- Loads CASIA-FASD dataset
- Trains EfficientNet-B0
- Saves best model to `data/models/best_model.pth`
- Creates tensorboard logs in `data/checkpoints/logs/`

**Monitor training:**
```bash
tensorboard --logdir=data/checkpoints/logs
```

### Evaluate Model

```bash
python scripts/evaluate.py
```

**Outputs:**
- Accuracy, Precision, Recall, F1
- APCER, BPCER, ACER metrics
- ROC curve: `roc_curve.png`
- Confusion matrix: `confusion_matrix.png`

---

## 🔧 Configuration

### Basic Settings

Edit `src/config/config.py`:

```python
# Adjust blink sensitivity
config.rule_based.ear_blink_threshold = 0.21  # Lower = easier

# Adjust smile sensitivity
config.rule_based.mar_smile_threshold = 0.5   # Lower = easier

# Adjust head turn sensitivity
config.rule_based.head_yaw_threshold = 20.0   # Degrees

# Challenge timeout
config.rule_based.challenge_timeout = 8.0     # Seconds

# Number of challenges
config.rule_based.min_challenges = 2
config.rule_based.max_challenges = 3
```

### Fusion Strategy

```python
# Hard AND - Both must pass (strictest)
config.fusion.fusion_mode = 'hard_and'

# Weighted - Score combination
config.fusion.fusion_mode = 'weighted'
config.fusion.rule_based_weight = 0.4
config.fusion.cnn_weight = 0.6

# Cascade - Sequential evaluation
config.fusion.fusion_mode = 'cascade'
config.fusion.cascade_order = ['rule_based', 'cnn']
```

---

## 🔗 Integration with Face Recognition

### During Signup

```python
from src.liveness.rule_based.active_liveness import create_detector

# Create detector
liveness = create_detector()

# Start verification
liveness.start_verification()

# Process frames
while liveness.is_session_active():
    ret, frame = camera.read()
    signals, state = liveness.process_frame(frame)

# Get result
result = liveness.get_result()

if result.is_live:
    # NOW capture face for enrollment
    face_encoding = your_face_recognition.encode(frame)
    database.save_user(user_id, face_encoding)
```

### During Login

```python
# Option 1: No liveness check (faster)
face_encoding = your_face_recognition.encode(frame)
user = database.match_user(face_encoding)

# Option 2: Quick liveness (1 challenge)
config.rule_based.min_challenges = 1
config.rule_based.max_challenges = 1
# Then run liveness + face recognition
```

See `scripts/integration_example.py` for complete example.

---

## 📈 Expected Performance

### Rule-Based Liveness

| Metric | Value |
|--------|-------|
| FPS (webcam) | 30+ |
| Verification time | 10-20 seconds |
| False rejection | Low (with good lighting) |
| Replay attack resistance | Very High |

### CNN Anti-Spoofing (CASIA-FASD)

| Metric | Target |
|--------|--------|
| ACER | < 10% |
| APCER | < 10% |
| BPCER | < 10% |
| AUC | > 0.95 |
| Inference FPS (GPU) | 50+ |

---

## 🐛 Troubleshooting

### Camera not opening
```python
# Try different camera index
config.rule_based.camera_index = 1  # or 2, 3...
```

### Face not detected
- Ensure good lighting
- Position face clearly in frame
- Check camera is not covered

### Blink not detected
- Blink naturally (not too fast)
- Ensure eyes are visible
- Adjust threshold if needed

### CNN model not found
- Train model first: `python scripts/train_cnn.py`
- Or use rule-based only (set `use_cnn_antispoof = False`)

### Import errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Check MediaPipe installation
python -c "import mediapipe as mp; print(mp.__version__)"
```

---

## 📚 Key Files Reference

| File | Purpose |
|------|---------|
| `scripts/demo.py` | Run real-time demo |
| `scripts/train_cnn.py` | Train CNN model |
| `scripts/evaluate.py` | Evaluate model |
| `scripts/integration_example.py` | Integration guide |
| `src/config/config.py` | All configuration |
| `src/liveness/rule_based/active_liveness.py` | Main detector API |
| `src/liveness/fusion/decision_engine.py` | Fusion logic |

---

## 🎯 Next Steps

1. ✅ **Run demo** - Test rule-based system
2. ✅ **Download dataset** - Get CASIA-FASD
3. ✅ **Train CNN** - Optional but recommended
4. ✅ **Integrate** - Connect to your face recognition
5. ✅ **Tune** - Adjust thresholds for your use case
6. ✅ **Deploy** - Production deployment

---

## 💡 Tips for Best Results

**Lighting:**
- Use consistent, front-facing light
- Avoid strong backlighting
- Indoor lighting is usually fine

**Camera:**
- Use 720p or better
- Position at eye level
- Maintain 30-50cm distance

**Performance:**
- Use GPU for CNN (10x faster)
- Reduce image size if slow
- Batch processing for multiple users

**Security:**
- Always use both layers in production
- Log all verification attempts
- Monitor failure rates
- Update datasets periodically

---

## 📧 Need Help?

This is a portfolio/resume project. The code is well-documented and modular.

**For understanding:**
- Read docstrings in each module
- Check `README.md` for architecture
- See integration example

**For customization:**
- Modify `config.py` for parameters
- Extend challenge types in `challenge_engine.py`
- Add new fusion strategies in `decision_engine.py`

---

**Ready to start? Run:**
```bash
python scripts/demo.py
```
