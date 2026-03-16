"""
detect_emotions.py  (improved version)
---------------------------------------
Fixes:
  - Prediction smoothing over last 5 frames (stops flickering)
  - Confidence threshold (won't show low-confidence predictions)
  - Temperature scaling (reduces overconfidence in Fear/Disgust)
  - Minimum face size filter
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

# ── Configuration ──────────────────────────────────────────────
DEFAULT_MODEL      = os.path.join("model", "emotion_model.keras")
CASCADE_PATH       = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
OUTPUT_DIR         = "outputs"
IMG_SIZE           = 48

EMOTION_LABELS     = ["Angry", "Disgust", "Fear", "Happy",
                      "Sad",   "Surprise", "Neutral"]

# Colours per emotion (BGR)
EMOTION_COLOURS = {
    "Angry"   : (0,   0,   220),
    "Disgust" : (0,   130, 0  ),
    "Fear"    : (120, 0,   180),
    "Happy"   : (0,   200, 200),
    "Sad"     : (200, 100, 0  ),
    "Surprise": (0,   180, 255),
    "Neutral" : (180, 180, 180),
}

# ── Key fix: manually adjust how much each emotion is boosted/penalised ──
# Increase a value  → that emotion shows up MORE
# Decrease a value  → that emotion shows up LESS
# Tune these if Fear is still over-predicted on your face
EMOTION_BIAS = {
    "Angry"   :  1.0,
    "Disgust" :  1.0,
    "Fear"    :  0.5,   # ← REDUCED  — was dominating predictions
    "Happy"   :  1.2,   # ← BOOSTED  — make happy easier to detect
    "Sad"     :  1.1,   # ← slightly boosted
    "Surprise":  1.0,
    "Neutral" :  1.2,   # ← BOOSTED  — neutral face should show neutral
}

CONFIDENCE_THRESHOLD = 0.30   # Don't show prediction below 30% confidence
SMOOTHING_FRAMES     = 5      # Average predictions over last N frames
TEMPERATURE          = 1.5    # >1 = softer probabilities (less overconfident)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_model(path):
    if not os.path.exists(path):
        sys.exit(f"[ERROR] Model not found: '{path}'")
    print(f"[INFO] Loading model from '{path}' ...")
    return tf.keras.models.load_model(path)


def load_cascade():
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        sys.exit("[ERROR] Could not load Haar Cascade.")
    return cascade


def softmax_with_temperature(logits, temperature=1.5):
    """
    Dividing by temperature > 1 makes the probability distribution
    softer — reduces extreme predictions like always showing Fear.
    """
    logits = logits / temperature
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def apply_bias(probs):
    """
    Multiply each emotion's probability by its bias factor,
    then renormalise. This lets us manually correct the model's
    known weaknesses (e.g. over-predicting Fear).
    """
    bias = np.array([EMOTION_BIAS[l] for l in EMOTION_LABELS])
    probs = probs * bias
    probs = probs / probs.sum()   # renormalise to sum to 1
    return probs


def preprocess_face(face_roi):
    face = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
    face = face.astype("float32") / 255.0
    return face.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def predict_emotion(model, face_input, prob_buffer):
    """
    1. Get raw model output
    2. Apply temperature scaling (soften)
    3. Apply emotion bias (fix Fear over-prediction)
    4. Add to rolling buffer
    5. Average over last N frames (smoothing)
    """
    raw = model.predict(face_input, verbose=0)[0]

    # Temperature scaling
    probs = softmax_with_temperature(raw, TEMPERATURE)

    # Bias correction
    probs = apply_bias(probs)

    # Add to smoothing buffer
    prob_buffer.append(probs)

    # Average over buffer
    avg_probs  = np.mean(prob_buffer, axis=0)
    class_idx  = int(np.argmax(avg_probs))
    label      = EMOTION_LABELS[class_idx]
    confidence = float(avg_probs[class_idx])

    return label, confidence, avg_probs


def draw_box(frame, x, y, w, h, colour):
    cv2.rectangle(frame, (x, y), (x+w, y+h), colour, 2)


def draw_label(frame, text, x, y, colour):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.75, 2)
    cv2.rectangle(frame, (x, y-th-14), (x+tw+10, y), colour, -1)
    cv2.putText(frame, text, (x+5, y-7), font, 0.75,
                (255,255,255), 2, cv2.LINE_AA)


def draw_bars(frame, probs, ox, oy):
    bar_max = 140
    bar_h   = 12
    gap     = 4
    font    = cv2.FONT_HERSHEY_SIMPLEX

    cv2.rectangle(frame, (ox-4, oy-4),
                  (ox+230, oy + 7*(bar_h+gap)+4), (30,30,30), -1)

    for i, (label, prob) in enumerate(zip(EMOTION_LABELS, probs)):
        y0     = oy + i*(bar_h+gap)
        bar_w  = max(1, int(prob * bar_max))
        colour = EMOTION_COLOURS[label]

        cv2.rectangle(frame, (ox+65, y0),
                      (ox+65+bar_max, y0+bar_h), (60,60,60), -1)
        cv2.rectangle(frame, (ox+65, y0),
                      (ox+65+bar_w,  y0+bar_h), colour, -1)
        cv2.putText(frame, f"{label:<8}", (ox, y0+bar_h-2),
                    font, 0.35, (220,220,220), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{prob*100:4.1f}%",
                    (ox+65+bar_max+4, y0+bar_h-2),
                    font, 0.33, (200,200,200), 1, cv2.LINE_AA)


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS:{fps:.1f}",
                (frame.shape[1]-90, frame.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,120), 1, cv2.LINE_AA)


def run_detection(model, cascade, camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera {camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # One smoothing buffer per face (we track one face for simplicity)
    prob_buffer = deque(maxlen=SMOOTHING_FRAMES)

    frame_count = 0
    t_prev      = time.time()

    print("[INFO] Detection running. Press Q to quit, S to save frame.")
    print(f"[INFO] Confidence threshold: {CONFIDENCE_THRESHOLD*100:.0f}%")
    print(f"[INFO] Fear bias: {EMOTION_BIAS['Fear']} (reduced to fix over-prediction)")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_count += 1
        t_now  = time.time()
        fps    = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        faces = cascade.detectMultiScale(
            gray_eq,
            scaleFactor  = 1.3,
            minNeighbors = 5,
            minSize      = (60, 60),   # Ignore tiny false detections
        )

        dominant_probs = None

        for (x, y, w, h) in faces:
            face_roi   = gray[y:y+h, x:x+w]
            face_input = preprocess_face(face_roi)

            emotion, confidence, probs = predict_emotion(
                model, face_input, prob_buffer
            )

            if dominant_probs is None:
                dominant_probs = probs

            # Only show label if confidence is above threshold
            colour = EMOTION_COLOURS[emotion]
            draw_box(frame, x, y, w, h, colour)

            if confidence >= CONFIDENCE_THRESHOLD:
                label_text = f"{emotion}  {confidence*100:.1f}%"
                draw_label(frame, label_text, x, y, colour)
            else:
                draw_label(frame, "Analysing...", x, y, (150,150,150))

        if dominant_probs is not None:
            draw_bars(frame, dominant_probs, 10, 12)

        status = f"{len(faces)} face(s) detected" if len(faces) > 0 else "No face detected"
        cv2.putText(frame, status,
                    (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0,220,0) if len(faces) > 0 else (0,80,220),
                    1, cv2.LINE_AA)

        draw_fps(frame, fps)
        cv2.imshow("Emotion Detector  [Q=Quit  S=Save]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            path = os.path.join(OUTPUT_DIR, f"frame_{frame_count:05d}.png")
            cv2.imwrite(path, frame)
            print(f"[INFO] Saved {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("[OK] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default=DEFAULT_MODEL)
    parser.add_argument("--camera", type=int, default=0)
    args    = parser.parse_args()
    model   = load_model(args.model)
    cascade = load_cascade()
    run_detection(model, cascade, args.camera)
