"""
detect_emotions_smart.py
------------------------
Instead of relying ONLY on the CNN (which is biased),
this script combines TWO approaches:

1. CNN model prediction (60% weight)
2. Facial geometry measurement (40% weight)
   - Mouth opening ratio → Happy / Sad
   - Eyebrow position → Angry
   - Eye opening → Surprise / Fear

This gives much more accurate real-time results
because geometry is measured directly from YOUR face.
"""

import argparse
import os
import sys
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf

# ══════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════
DEFAULT_MODEL   = os.path.join("model", "emotion_model.keras")
CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
EYE_CASCADE     = cv2.data.haarcascades + "haarcascade_eye.xml"
SMILE_CASCADE   = cv2.data.haarcascades + "haarcascade_smile.xml"
OUTPUT_DIR      = "outputs"
IMG_SIZE        = 48

EMOTION_LABELS  = ["Angry", "Disgust", "Fear", "Happy",
                   "Sad",   "Surprise", "Neutral"]

EMOTION_COLOURS = {
    "Angry"   : (0,   50,  220),
    "Disgust" : (0,   160, 50 ),
    "Fear"    : (150, 0,   180),
    "Happy"   : (0,   210, 210),
    "Sad"     : (210, 120, 0  ),
    "Surprise": (0,   190, 255),
    "Neutral" : (160, 160, 160),
}

# How much weight to give CNN vs geometry
CNN_WEIGHT      = 0.55
GEOMETRY_WEIGHT = 0.45

SMOOTHING_FRAMES     = 6
CONFIDENCE_THRESHOLD = 0.25
TEMPERATURE          = 1.5

# Neutral bias — reduce Fear/Disgust which are rarely seen in real life
EMOTION_BIAS = {
    "Angry"   : 1.2,
    "Disgust" : 0.4,
    "Fear"    : 0.4,
    "Happy"   : 1.2,
    "Sad"     : 1.1,
    "Surprise": 1.0,
    "Neutral" : 1.2,
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# GEOMETRY-BASED EMOTION DETECTION
# Uses Haar cascades for eyes and smile as direct measurements
# ══════════════════════════════════════════════════════════════

def load_cascades():
    face_cas  = cv2.CascadeClassifier(CASCADE_PATH)
    eye_cas   = cv2.CascadeClassifier(EYE_CASCADE)
    smile_cas = cv2.CascadeClassifier(SMILE_CASCADE)
    return face_cas, eye_cas, smile_cas


def detect_geometry_probs(gray_face_roi, eye_cas, smile_cas):
    """
    Measure facial features directly and return geometry-based
    probability estimates for each emotion.

    Logic:
      - Smile detected + wide    → Happy HIGH
      - No smile + mouth corners → Sad HIGH
      - Eyes narrowed            → Angry HIGH
      - Both eyes wide open      → Surprise HIGH
      - No strong features       → Neutral HIGH
    """
    h, w = gray_face_roi.shape
    probs = np.array([0.1, 0.02, 0.05, 0.1, 0.1, 0.05, 0.3],
                     dtype="float32")  # base neutral

    # ── Smile detection (lower half of face) ──────────────────
    lower_face = gray_face_roi[h//2:, :]
    smiles = smile_cas.detectMultiScale(
        lower_face,
        scaleFactor  = 1.7,
        minNeighbors = 22,
        minSize      = (int(w*0.25), int(h*0.08)),
    )

    smile_detected = len(smiles) > 0
    smile_strength = 0.0
    if smile_detected:
        # Wider smile = higher confidence
        for (sx, sy, sw, sh) in smiles:
            smile_strength = max(smile_strength, sw / w)

    # ── Eye detection (upper half of face) ────────────────────
    upper_face = gray_face_roi[:h//2, :]
    eyes = eye_cas.detectMultiScale(
        upper_face,
        scaleFactor  = 1.1,
        minNeighbors = 5,
        minSize      = (int(w*0.1), int(h*0.08)),
    )
    n_eyes = len(eyes)

    # ── Build geometry probability vector ─────────────────────
    if smile_detected and smile_strength > 0.35:
        # Big wide smile → definitely Happy
        probs[3] = 0.75   # Happy
        probs[6] = 0.10   # Neutral
        probs[4] = 0.05   # Sad
        probs[0] = 0.05   # Angry
    elif smile_detected and smile_strength > 0.20:
        # Smaller smile → probably Happy
        probs[3] = 0.55   # Happy
        probs[6] = 0.20   # Neutral
        probs[4] = 0.10   # Sad
    elif n_eyes == 0:
        # Eyes not detected → squinting → Angry or Disgust
        probs[0] = 0.50   # Angry
        probs[1] = 0.15   # Disgust
        probs[6] = 0.15   # Neutral
        probs[4] = 0.10   # Sad
    elif n_eyes >= 2:
        # Both eyes clearly open → relaxed or surprised
        probs[6] = 0.45   # Neutral
        probs[5] = 0.20   # Surprise
        probs[3] = 0.15   # Happy
        probs[4] = 0.10   # Sad
    else:
        # One eye — ambiguous
        probs[6] = 0.40   # Neutral
        probs[4] = 0.20   # Sad
        probs[0] = 0.15   # Angry

    # Normalise to sum to 1
    probs = probs / probs.sum()
    return probs, smile_detected, n_eyes


# ══════════════════════════════════════════════════════════════
# CNN PREDICTION
# ══════════════════════════════════════════════════════════════

def load_model(path):
    if not os.path.exists(path):
        h5 = path.replace(".keras", ".h5")
        if os.path.exists(h5):
            path = h5
        else:
            sys.exit(f"[ERROR] Model not found: {path}")
    print(f"[INFO] Loading model: {path}")
    return tf.keras.models.load_model(path, compile=False)


def preprocess_face(gray_roi):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    roi   = clahe.apply(gray_roi)
    face  = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    face  = face.astype("float32") / 255.0
    return face.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def cnn_predict(model, face_input):
    raw   = model.predict(face_input, verbose=0)[0]
    # Temperature scaling
    scaled = raw / TEMPERATURE
    e      = np.exp(scaled - np.max(scaled))
    probs  = e / e.sum()
    # Bias correction
    bias   = np.array([EMOTION_BIAS[l] for l in EMOTION_LABELS], "float32")
    probs  = probs * bias
    return probs / probs.sum()


# ══════════════════════════════════════════════════════════════
# COMBINED PREDICTION
# ══════════════════════════════════════════════════════════════

def combined_predict(model, gray_roi, eye_cas, smile_cas, prob_buffer):
    """
    Weighted average of CNN + geometry predictions.
    Geometry is a strong signal for Happy (smile) and Angry (no eyes).
    """
    face_input = preprocess_face(gray_roi)

    cnn_probs  = cnn_predict(model, face_input)
    geo_probs, smile_detected, n_eyes = detect_geometry_probs(
        gray_roi, eye_cas, smile_cas
    )

    # Weighted combination
    combined = (CNN_WEIGHT * cnn_probs) + (GEOMETRY_WEIGHT * geo_probs)
    combined = combined / combined.sum()

    # Smoothing
    prob_buffer.append(combined)
    avg        = np.mean(prob_buffer, axis=0)
    idx        = int(np.argmax(avg))
    label      = EMOTION_LABELS[idx]
    confidence = float(avg[idx])

    return label, confidence, avg, smile_detected, n_eyes


# ══════════════════════════════════════════════════════════════
# HUD DRAWING
# ══════════════════════════════════════════════════════════════

def draw_rounded_rect(img, x1, y1, x2, y2, colour, r=10, alpha=0.75):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1+r, y1), (x2-r, y2), colour, -1)
    cv2.rectangle(overlay, (x1, y1+r), (x2, y2-r), colour, -1)
    for cx, cy, a1 in [(x1+r,y1+r,180),(x2-r,y1+r,270),
                       (x1+r,y2-r,90), (x2-r,y2-r,0)]:
        cv2.ellipse(overlay, (cx,cy), (r,r), a1, 0, 90, colour, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)


def draw_face_box(frame, x, y, w, h, colour, label, confidence):
    c  = min(w, h) // 4
    tk = 2
    # Corner brackets
    for pts in [[(x,y),(x+c,y)], [(x,y),(x,y+c)],
                [(x+w,y),(x+w-c,y)], [(x+w,y),(x+w,y+c)],
                [(x,y+h),(x+c,y+h)], [(x,y+h),(x,y+h-c)],
                [(x+w,y+h),(x+w-c,y+h)], [(x+w,y+h),(x+w,y+h-c)]]:
        cv2.line(frame, pts[0], pts[1], colour, tk)

    # Label
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"  {label}  {confidence*100:.0f}%"
    (tw, th), _ = cv2.getTextSize(text, font, 0.65, 2)
    draw_rounded_rect(frame, x, y-th-14, x+tw+8, y+2, colour, r=7, alpha=0.85)
    cv2.putText(frame, text, (x+4, y-6),
                font, 0.65, (255,255,255), 2, cv2.LINE_AA)


def draw_panel(frame, probs, top_emotion, smile, n_eyes, ox=10, oy=10):
    pw   = 245
    bh   = 13
    gap  = 5
    ph   = 50 + len(EMOTION_LABELS)*(bh+gap) + 30
    draw_rounded_rect(frame, ox, oy, ox+pw, oy+ph, (20,20,20), r=10, alpha=0.72)

    # Top emotion
    c = EMOTION_COLOURS[top_emotion]
    cv2.putText(frame, top_emotion.upper(),
                (ox+10, oy+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2, cv2.LINE_AA)

    # Geometry indicators
    smile_txt = "Smile: YES" if smile else "Smile: NO"
    eyes_txt  = f"Eyes: {n_eyes}"
    cv2.putText(frame, smile_txt, (ox+10, oy+44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                (0,210,100) if smile else (100,100,100), 1, cv2.LINE_AA)
    cv2.putText(frame, eyes_txt, (ox+110, oy+44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150,150,255), 1, cv2.LINE_AA)

    # Bars
    bx      = ox + 72
    bar_max = pw - 82 - 44
    for i, (lbl, prob) in enumerate(zip(EMOTION_LABELS, probs)):
        y0    = oy + 52 + i*(bh+gap)
        bw    = max(1, int(prob * bar_max))
        col   = EMOTION_COLOURS[lbl]
        is_top = lbl == top_emotion
        cv2.rectangle(frame, (bx, y0), (bx+bar_max, y0+bh), (50,50,50), -1)
        cv2.rectangle(frame, (bx, y0), (bx+bw,      y0+bh), col, -1)
        if is_top:
            cv2.rectangle(frame, (bx,y0),(bx+bar_max,y0+bh), col, 1)
        cv2.putText(frame, lbl[:7], (ox+8, y0+bh-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (255,255,255) if is_top else (170,170,170), 1)
        cv2.putText(frame, f"{prob*100:.1f}%",
                    (bx+bar_max+3, y0+bh-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    (255,255,255) if is_top else (130,130,130), 1)


def draw_status(frame, n_faces, fps):
    h, w = frame.shape[:2]
    draw_rounded_rect(frame, 0, h-26, w, h, (15,15,15), r=0, alpha=0.72)
    cv2.putText(frame,
                f"  Faces:{n_faces}  FPS:{fps:.1f}  "
                f"Q=Quit  S=Screenshot  R=Reset",
                (8, h-9), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (180,180,180), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════

def run(model, face_cas, eye_cas, smile_cas, camera=0):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera {camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    prob_buffer = deque(maxlen=SMOOTHING_FRAMES)
    last_label  = "Neutral"
    t_prev      = time.time()
    frame_count = 0

    print("=" * 50)
    print("  Smart Emotion Detector — Ready!")
    print("  CNN + Facial Geometry combined")
    print("=" * 50)
    print("  Q=Quit  S=Screenshot  R=Reset buffer")
    print("=" * 50 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_count += 1
        t_now  = time.time()
        fps    = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        fh, fw = frame.shape[:2]
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_e = cv2.equalizeHist(gray)

        faces = face_cas.detectMultiScale(
            gray_e, scaleFactor=1.2,
            minNeighbors=6, minSize=(55,55)
        )

        dom_probs  = None
        dom_smile  = False
        dom_eyes   = 0

        for (x, y, w, h) in faces:
            # Slightly expand ROI
            pad = int(0.04 * min(w, h))
            x1  = max(0, x-pad);  y1 = max(0, y-pad)
            x2  = min(fw, x+w+pad); y2 = min(fh, y+h+pad)
            roi = gray[y1:y2, x1:x2]

            label, conf, probs, smile, n_eyes = combined_predict(
                model, roi, eye_cas, smile_cas, prob_buffer
            )
            last_label = label

            if dom_probs is None:
                dom_probs = probs
                dom_smile = smile
                dom_eyes  = n_eyes

            colour = EMOTION_COLOURS[label]
            if conf >= CONFIDENCE_THRESHOLD:
                draw_face_box(frame, x, y, w, h, colour, label, conf)
            else:
                draw_face_box(frame, x, y, w, h,
                              (100,100,100), "...", conf)

        if dom_probs is not None:
            draw_panel(frame, dom_probs, last_label,
                       dom_smile, dom_eyes, ox=10, oy=10)
        else:
            cv2.putText(frame,
                        "No face — move closer or improve lighting",
                        (fw//2-220, fh//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (80,80,255), 1, cv2.LINE_AA)

        draw_status(frame, len(faces), fps)
        cv2.imshow("Smart Emotion Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(OUTPUT_DIR, f"emotion_{ts}.png")
            cv2.imwrite(path, frame)
            print(f"[INFO] Saved → {path}")
        elif key == ord("r"):
            prob_buffer.clear()
            last_label = "Neutral"
            print("[INFO] Buffer reset.")

    cap.release()
    cv2.destroyAllWindows()
    print("[OK] Closed.")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

    p = argparse.ArgumentParser()
    p.add_argument("--model",  default=DEFAULT_MODEL)
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()

    model = load_model(args.model)
    face_cas, eye_cas, smile_cas = load_cascades()
    run(model, face_cas, eye_cas, smile_cas, args.camera)
