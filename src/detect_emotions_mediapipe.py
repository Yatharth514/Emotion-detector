"""
detect_emotions_mediapipe.py  (Optional – higher accuracy face detection)
--------------------------------------------------------------------------
Same real-time emotion detection but uses MediaPipe Face Detection instead
of Haar Cascade.

Why MediaPipe?
  • Runs a BlazeFace neural network – more accurate than Haar Cascade,
    especially on tilted or partially occluded faces.
  • Provides 6 facial key-points (eyes, nose, mouth corners, ears)
    that can be used for additional preprocessing.
  • Still real-time: 30–60 fps on CPU.

Install extra dependency:
  pip install mediapipe

Usage:
  python src/detect_emotions_mediapipe.py
  python src/detect_emotions_mediapipe.py --model model/emotion_model.keras
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

try:
    import mediapipe as mp
except ImportError:
    sys.exit(
        "[ERROR] MediaPipe not installed.\n"
        "Install it with:  pip install mediapipe"
    )

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
DEFAULT_MODEL   = os.path.join("model", "emotion_model.keras")
OUTPUT_DIR      = "outputs"
IMG_SIZE        = 48

EMOTION_LABELS  = ["Angry", "Disgust", "Fear", "Happy",
                   "Sad",   "Surprise", "Neutral"]

EMOTION_COLOURS = {
    "Angry"   : (0,   0,   220),
    "Disgust" : (0,   130, 0  ),
    "Fear"    : (120, 0,   180),
    "Happy"   : (0,   200, 200),
    "Sad"     : (200, 100, 0  ),
    "Surprise": (0,   180, 255),
    "Neutral" : (180, 180, 180),
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# MediaPipe setup
mp_face    = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils


# ──────────────────────────────────────────────────────────────
# UTILITIES  (identical to Haar Cascade version)
# ──────────────────────────────────────────────────────────────
def load_model(path: str) -> tf.keras.Model:
    if not os.path.exists(path):
        sys.exit(f"[ERROR] Model not found: '{path}'")
    print(f"[INFO] Loading model from '{path}' …")
    return tf.keras.models.load_model(path)


def preprocess_face(face_roi: np.ndarray) -> np.ndarray:
    """Resize, normalise, and add batch + channel dimensions."""
    gray  = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    face  = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    face  = face.astype("float32") / 255.0
    face  = np.expand_dims(face, axis=-1)
    face  = np.expand_dims(face, axis=0)
    return face


def predict_emotion(model, face_input: np.ndarray):
    probs      = model.predict(face_input, verbose=0)[0]
    class_idx  = int(np.argmax(probs))
    label      = EMOTION_LABELS[class_idx]
    confidence = float(probs[class_idx])
    return label, confidence, probs


def bbox_from_detection(detection, h: int, w: int):
    """
    Convert a MediaPipe relative bounding box to pixel coordinates.
    MediaPipe returns values in [0, 1]; multiply by image dims to get pixels.
    """
    bb  = detection.location_data.relative_bounding_box
    x   = max(0, int(bb.xmin  * w))
    y   = max(0, int(bb.ymin  * h))
    bw  = int(bb.width  * w)
    bh  = int(bb.height * h)
    # Clamp to image boundaries
    x2  = min(w, x + bw)
    y2  = min(h, y + bh)
    return x, y, x2 - x, y2 - y


# ──────────────────────────────────────────────────────────────
# DRAWING HELPERS (condensed versions from detect_emotions.py)
# ──────────────────────────────────────────────────────────────
def draw_box_and_label(frame, x, y, w, h, label, confidence, colour):
    # Box
    cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
    # Label background
    text  = f"{label} {confidence*100:.1f}%"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.rectangle(frame, (x, y - th - 14), (x + tw + 10, y), colour, -1)
    cv2.putText(frame, text, (x + 5, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)


def draw_fps(frame, fps: float):
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (frame.shape[1] - 110, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────────────────────
def run_detection(model, camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera {camera_index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    t_prev      = time.time()

    # min_detection_confidence controls sensitivity:
    #   lower → detects more faces but more false positives
    with mp_face.FaceDetection(min_detection_confidence=0.6) as detector:
        print("[INFO] MediaPipe face detector ready. Press Q to quit.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_count += 1
            t_now = time.time()
            fps   = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now

            h, w = frame.shape[:2]

            # MediaPipe requires RGB
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)

            if results.detections:
                for detection in results.detections:
                    x, y, bw, bh = bbox_from_detection(detection, h, w)

                    # Safety check – ensure non-zero ROI
                    if bw < 10 or bh < 10:
                        continue

                    face_roi   = frame[y:y + bh, x:x + bw]
                    face_input = preprocess_face(face_roi)

                    emotion, confidence, _ = predict_emotion(model, face_input)
                    colour = EMOTION_COLOURS[emotion]

                    draw_box_and_label(frame, x, y, bw, bh,
                                       emotion, confidence, colour)

                    # MediaPipe keypoints (optional overlay)
                    # mp_drawing.draw_detection(frame, detection)

            draw_fps(frame, fps)

            status = (f"{len(results.detections)} face(s)"
                      if results.detections else "No face detected")
            cv2.putText(frame, status,
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 220, 0) if results.detections else (0, 80, 220),
                        1, cv2.LINE_AA)

            cv2.imshow("Emotion Detection – MediaPipe  [Q=Quit  S=Save]", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                path = os.path.join(OUTPUT_DIR, f"mp_frame_{frame_count:05d}.png")
                cv2.imwrite(path, frame)
                print(f"[INFO] Saved {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("[✓] Done.")


# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default=DEFAULT_MODEL)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model = load_model(args.model)
    run_detection(model, camera_index=args.camera)
