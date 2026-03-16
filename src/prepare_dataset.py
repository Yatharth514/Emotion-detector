"""
prepare_dataset.py  (folder-image version)
-------------------------------------------
Works with the folder-based FER2013 dataset structure:
  data/raw/train/angry/  *.png or *.jpg
  data/raw/train/disgust/ ...
  data/raw/train/happy/  ...
  ...
  data/raw/test/angry/   ...
  ...
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ── Configuration ──────────────────────────────────────────────
TRAIN_DIR     = os.path.join("data", "raw", "train")
TEST_DIR      = os.path.join("data", "raw", "test")
PROCESSED_DIR = os.path.join("data", "processed")
IMG_SIZE      = 48

EMOTION_LABELS = {
    "angry"   : 0,
    "disgust" : 1,
    "fear"    : 2,
    "happy"   : 3,
    "neutral" : 4,
    "sad"     : 5,
    "surprise": 6,
}

LABEL_NAMES = ["Angry","Disgust","Fear","Happy","Neutral","Sad","Surprise"]

os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_images_from_dir(base_dir):
    """Load all images from emotion subfolders into arrays."""
    X, y = [], []
    for emotion_name, label in EMOTION_LABELS.items():
        folder = os.path.join(base_dir, emotion_name)
        if not os.path.exists(folder):
            print(f"  [WARNING] Folder not found: {folder}")
            continue
        files = os.listdir(folder)
        print(f"  Loading {emotion_name:<10}: {len(files)} images")
        for fname in files:
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fpath = os.path.join(folder, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0
            X.append(img)
            y.append(label)
    X = np.array(X)[..., np.newaxis]   # shape (N, 48, 48, 1)
    y = np.array(y, dtype="int32")
    return X, y


def plot_sample_grid(X, y):
    fig, axes = plt.subplots(5, 5, figsize=(10, 10))
    idxs = np.random.choice(len(X), 25, replace=False)
    for ax, i in zip(axes.flat, idxs):
        ax.imshow(X[i].squeeze(), cmap="gray")
        ax.set_title(LABEL_NAMES[y[i]], fontsize=9)
        ax.axis("off")
    plt.suptitle("FER2013 Sample Images", fontsize=14)
    plt.tight_layout()
    out = os.path.join(PROCESSED_DIR, "sample_grid.png")
    plt.savefig(out, dpi=100)
    plt.close()
    print(f"[INFO] Sample grid saved to '{out}'")


def plot_class_distribution(y_train):
    counts = np.bincount(y_train, minlength=7)
    plt.figure(figsize=(9, 5))
    bars = plt.bar(LABEL_NAMES, counts, color="steelblue", edgecolor="black")
    for bar, cnt in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 20, str(cnt),
                 ha="center", fontsize=9)
    plt.title("Training Set — Emotion Class Distribution")
    plt.ylabel("Number of Samples")
    plt.tight_layout()
    out = os.path.join(PROCESSED_DIR, "class_distribution.png")
    plt.savefig(out, dpi=100)
    plt.close()
    print(f"[INFO] Class distribution saved to '{out}'")


if __name__ == "__main__":
    print("[INFO] Loading TRAIN images ...")
    X_train, y_train = load_images_from_dir(TRAIN_DIR)
    print(f"  Train total: {X_train.shape}")

    # Split 10% of train → validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.10,
        random_state=42, stratify=y_train
    )
    print(f"  After split — Train: {X_train.shape}  Val: {X_val.shape}")

    print("\n[INFO] Loading TEST images ...")
    X_test, y_test = load_images_from_dir(TEST_DIR)
    print(f"  Test total: {X_test.shape}")

    # Save arrays
    for name, (X, y) in [("train",(X_train,y_train)),
                          ("val",  (X_val,  y_val)),
                          ("test", (X_test, y_test))]:
        np.save(os.path.join(PROCESSED_DIR, f"X_{name}.npy"), X)
        np.save(os.path.join(PROCESSED_DIR, f"y_{name}.npy"), y)
        print(f"[INFO] Saved {name} → {PROCESSED_DIR}/")

    plot_sample_grid(X_train, y_train)
    plot_class_distribution(y_train)

    print("\n[OK] Dataset preparation complete!")
