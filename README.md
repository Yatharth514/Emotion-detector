# 🎭 Real-Time Face Mood Detection System

A production-ready Python application that detects faces from a live webcam feed and classifies emotions in real time using a custom-trained CNN on the FER2013 dataset.

---

## 📁 Project Structure

```
face_mood_detection/
│
├── src/
│   ├── prepare_dataset.py          # Download & preprocess FER2013
│   ├── model.py                    # CNN architecture definition
│   ├── train.py                    # Model training script
│   ├── detect_emotions.py          # Real-time detection (Haar Cascade)
│   └── detect_emotions_mediapipe.py# Real-time detection (MediaPipe) [optional]
│
├── utils/
│   └── helpers.py                  # Shared utility functions
│
├── data/
│   ├── raw/                        # ← Place fer2013.csv here
│   └── processed/                  # Auto-generated .npy arrays
│
├── model/                          # Saved trained models (.keras / .h5)
├── logs/                           # Training history CSV + curve plots
├── outputs/                        # Saved webcam screenshots
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone or download this project

```bash
cd face_mood_detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate:
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Install MediaPipe for improved detection

```bash
pip install mediapipe
```

---

## 📦 Dataset Preparation

FER2013 is a well-known public emotion dataset with **35,887 images** (48×48 grayscale) across 7 emotion classes.

### Download FER2013

1. Go to: **https://www.kaggle.com/datasets/msambare/fer2013**
2. Sign in / create a free Kaggle account
3. Click **Download** → you'll get `fer2013.csv`
4. Move the file to:

```
data/raw/fer2013.csv
```

### Run the preparation script

```bash
python src/prepare_dataset.py
```

This will:
- Parse the CSV → convert pixel strings to NumPy arrays
- Split into train / validation / test sets
- Save `.npy` arrays to `data/processed/`
- Generate `data/processed/sample_grid.png` (sanity check)
- Generate `data/processed/class_distribution.png`

---

## 🧠 Model Architecture

```
Input (48×48×1)
     │
     ▼
Block 1:  Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout(0.25)
     │
     ▼
Block 2:  Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout(0.25)
     │
     ▼
Block 3:  Conv2D(128)→ BN → ReLU → Conv2D(128)→ BN → ReLU → MaxPool → Dropout(0.25)
     │
     ▼
Flatten
     │
     ▼
Dense(512) → BN → ReLU → Dropout(0.50)
Dense(256) → BN → ReLU → Dropout(0.50)
Dense(7, softmax)
     │
     ▼
Output: [Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral]
```

### Why this design?

| Component | Purpose |
|-----------|---------|
| Stacked 3×3 Conv | Builds features from simple edges → complex facial structures |
| Batch Normalisation | Speeds training; reduces sensitivity to initialisation |
| MaxPooling | Reduces spatial size; adds translational invariance |
| Dropout | Prevents overfitting by randomly zeroing activations |
| Class weights | Corrects for imbalanced classes (Disgust has ~10× fewer samples than Happy) |
| Data augmentation | Random flip/rotate/shift/zoom creates more diverse training examples |

---

## 🏋️ Training

```bash
python src/train.py
```

Training configuration (edit at the top of `train.py`):

| Parameter | Default |
|-----------|---------|
| Epochs | 60 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Early stopping patience | 15 epochs |
| LR reduction patience | 7 epochs |

After training, find:
- `model/emotion_model.keras` – final model
- `model/emotion_model_best.keras` – best checkpoint (by val_accuracy)
- `logs/training_curves.png` – accuracy / loss plots
- `logs/confusion_matrix.png` – per-class performance
- `logs/training_history.csv` – epoch metrics

Expected accuracy: **~65–68%** on the test set (FER2013 is a hard dataset; human-level accuracy is ~65%).

---

## 🎥 Real-Time Detection

### Option A – Haar Cascade (default, no extra dependencies)

```bash
python src/detect_emotions.py
```

```bash
# Use a different camera index (e.g., external webcam)
python src/detect_emotions.py --camera 1

# Use a specific model file
python src/detect_emotions.py --model model/emotion_model.keras
```

### Option B – MediaPipe (higher accuracy, requires `pip install mediapipe`)

```bash
python src/detect_emotions_mediapipe.py
```

### Controls

| Key | Action |
|-----|--------|
| **Q** or **Esc** | Quit |
| **S** | Save current frame to `outputs/` |

### What you'll see

```
┌─────────────────────────────────────────┐
│ Angry     ████░░░░░░░░   23.1%          │
│ Disgust   █░░░░░░░░░░░    4.2%          │
│ Fear      ██░░░░░░░░░░    8.7%          │
│ Happy     ████████████   52.3%  ◄ TOP   │
│ Sad       ██░░░░░░░░░░    6.9%          │
│ Surprise  ██░░░░░░░░░░    3.1%          │
│ Neutral   ██░░░░░░░░░░    1.7%          │
│                                          │
│   ┌──────────────┐                       │
│   │  😊  Happy  │  52.3%                │
│   └──────────────┘                       │
│                                          │
│  Faces detected: 1          FPS: 28.4   │
└─────────────────────────────────────────┘
```

---

## 🚀 Running the Full Pipeline

```bash
# Step 1: Prepare data
python src/prepare_dataset.py

# Step 2: Train model (~30–90 min depending on GPU)
python src/train.py

# Step 3: Run real-time detection
python src/detect_emotions.py
```

---

## ⚡ Performance Tips

| Tip | Effect |
|-----|--------|
| Use a GPU (CUDA) | 5–10× faster training |
| Reduce `scaleFactor` in Haar Cascade | More face detections, slightly slower |
| Increase `BATCH_SIZE` to 128 | Faster training (needs more RAM) |
| Use `emotion_model.keras` over `.h5` | Faster load times |
| Use MediaPipe over Haar Cascade | Better detection quality |

---

## 🌐 Web App Deployment (Optional Extension)

To turn this into a web application:

### Option 1 – Flask (simple)

```python
from flask import Flask, Response
import cv2, numpy as np, tensorflow as tf

app = Flask(__name__)
model = tf.keras.models.load_model("model/emotion_model.keras")

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        # ... run detection on frame ...
        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buffer.tobytes() + b"\r\n")

@app.route("/video")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")
```

### Option 2 – Streamlit (easiest)

```bash
pip install streamlit streamlit-webrtc
```

### Option 3 – FastAPI + WebSocket (production)

Use `WebSocket` to stream frames from the browser → server → annotated response.

### Option 4 – ONNX export (for edge / browser deployment)

```python
import tf2onnx
model = tf.keras.models.load_model("model/emotion_model.keras")
tf2onnx.convert.from_keras(model, output_path="model/emotion_model.onnx")
```
Then use `onnxruntime` or `onnx.js` in the browser.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|---------|
| `FileNotFoundError: fer2013.csv` | Download from Kaggle and place in `data/raw/` |
| `Model not found` | Train the model first with `python src/train.py` |
| Camera won't open | Try `--camera 1` or check permissions |
| Low FPS | Reduce frame resolution; use GPU; skip frames |
| Low accuracy | Train more epochs; try transfer learning (MobileNet) |
| `ModuleNotFoundError: mediapipe` | `pip install mediapipe` |

---

## 📊 Dataset Info

| Property | Value |
|----------|-------|
| Dataset | FER2013 |
| Images | 35,887 |
| Image size | 48×48 grayscale |
| Classes | 7 emotions |
| Train split | ~28,709 |
| Val split | ~3,589 |
| Test split | ~3,589 |

---

## 📜 License

This project is for educational and research purposes.
FER2013 dataset: © Kaggle / original authors.
