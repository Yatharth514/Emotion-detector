"""
utils/helpers.py
----------------
Shared utility functions used by training and inference scripts.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

IMG_SIZE = 48

EMOTION_LABELS = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad",   "Surprise", "Neutral",
]

EMOTION_COLOURS_MPL = [
    "#e74c3c", "#27ae60", "#8e44ad", "#16a085",
    "#d35400", "#2980b9", "#7f8c8d",
]


def resize_and_normalise(face_roi: np.ndarray) -> np.ndarray:
    """
    Takes a greyscale face crop (any size) and returns a
    (1, 48, 48, 1) float32 array ready for model.predict().
    """
    face = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
    face = face.astype("float32") / 255.0
    return face.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def top_k_emotions(probs: np.ndarray, k: int = 3):
    """Return the top-k (label, probability) pairs, sorted descending."""
    idxs = np.argsort(probs)[::-1][:k]
    return [(EMOTION_LABELS[i], float(probs[i])) for i in idxs]


def plot_prediction(image: np.ndarray, probs: np.ndarray,
                    save_path: str | None = None):
    """
    Side-by-side plot: the face image on the left,
    horizontal bar chart of probabilities on the right.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4),
                             gridspec_kw={"width_ratios": [1, 2]})

    # Face
    axes[0].imshow(image.squeeze(), cmap="gray")
    axes[0].set_title("Input Face", fontsize=12)
    axes[0].axis("off")

    # Probabilities
    colours = [EMOTION_COLOURS_MPL[i] for i in range(len(EMOTION_LABELS))]
    y_pos   = np.arange(len(EMOTION_LABELS))
    bars    = axes[1].barh(y_pos, probs * 100, color=colours, edgecolor="white")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(EMOTION_LABELS, fontsize=11)
    axes[1].set_xlabel("Probability (%)")
    axes[1].set_title("Emotion Probabilities", fontsize=12)
    axes[1].set_xlim(0, 100)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)

    # Percentage labels on bars
    for bar, prob in zip(bars, probs):
        if prob > 0.03:
            axes[1].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                         f"{prob*100:.1f}%", va="center", fontsize=9)

    predicted = EMOTION_LABELS[int(np.argmax(probs))]
    fig.suptitle(f"Predicted Emotion: {predicted}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[INFO] Plot saved to '{save_path}'")
    else:
        plt.show()
    plt.close()


def ensure_dir(path: str):
    """Create directory (and parents) if it doesn't exist."""
    os.makedirs(path, exist_ok=True)
