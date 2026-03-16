"""
train.py
--------
Trains the CNN emotion classifier on the FER2013 dataset.

Before running:
  1. Place fer2013.csv in data/raw/
  2. Run:  python src/prepare_dataset.py
  3. Then: python src/train.py

Saved artefacts
  model/emotion_model.h5      ← final trained model
  model/emotion_model.keras   ← same model, newer format
  logs/training_history.csv   ← epoch-by-epoch metrics
  logs/training_curves.png    ← accuracy / loss plots
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.utils        import to_categorical
from tensorflow.keras.optimizers   import Adam
from tensorflow.keras.callbacks    import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Local imports
sys.path.insert(0, os.path.dirname(__file__))
from model import build_emotion_cnn

# ──────────────────────────────────────────────────────────────
# CONFIGURATION  (tweak here, nowhere else)
# ──────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
MODEL_DIR     = "model"
LOG_DIR       = "logs"

EPOCHS        = 60
BATCH_SIZE    = 64
LEARNING_RATE = 1e-3
NUM_CLASSES   = 7
IMG_SIZE      = 48

EMOTION_LABELS = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad",   "Surprise", "Neutral",
]

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR,   exist_ok=True)

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ──────────────────────────────────────────────────────────────
# STEP 1 – Load preprocessed arrays
# ──────────────────────────────────────────────────────────────
def load_data():
    """Load the .npy files produced by prepare_dataset.py."""
    print("[INFO] Loading preprocessed data …")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    print(f"  Train : {X_train.shape}  labels: {y_train.shape}")
    print(f"  Val   : {X_val.shape}  labels: {y_val.shape}")
    print(f"  Test  : {X_test.shape}  labels: {y_test.shape}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


# ──────────────────────────────────────────────────────────────
# STEP 2 – One-hot encode labels
# ──────────────────────────────────────────────────────────────
def encode_labels(*label_arrays):
    """Convert integer labels to one-hot vectors."""
    return [to_categorical(y, num_classes=NUM_CLASSES) for y in label_arrays]


# ──────────────────────────────────────────────────────────────
# STEP 3 – Data augmentation (training only)
# ──────────────────────────────────────────────────────────────
def make_generators(X_train, y_train_ohe, X_val, y_val_ohe):
    """
    ImageDataGenerator applies random transformations on-the-fly during
    training to artificially increase dataset diversity and prevent
    overfitting.

    Augmentations used:
      rotation_range    – rotate ±10°
      zoom_range        – random zoom in/out ±10 %
      width_shift_range – horizontal shift ±10 %
      height_shift_range– vertical shift ±10 %
      horizontal_flip   – mirror image (symmetric faces)
      fill_mode         – fill newly created pixels by reflecting

    The validation generator applies NO augmentation – we want
    deterministic evaluation metrics.
    """
    train_aug = ImageDataGenerator(
        rotation_range     = 10,
        zoom_range         = 0.10,
        width_shift_range  = 0.10,
        height_shift_range = 0.10,
        horizontal_flip    = True,
        fill_mode          = "reflect",
    )

    val_aug = ImageDataGenerator()   # No augmentation for validation

    train_gen = train_aug.flow(X_train, y_train_ohe, batch_size=BATCH_SIZE,
                               shuffle=True, seed=SEED)
    val_gen   = val_aug.flow(X_val,   y_val_ohe,   batch_size=BATCH_SIZE,
                             shuffle=False)
    return train_gen, val_gen


# ──────────────────────────────────────────────────────────────
# STEP 4 – Compute class weights (FER2013 is imbalanced)
# ──────────────────────────────────────────────────────────────
def compute_class_weights(y_train: np.ndarray) -> dict:
    """
    'Disgust' has only ~450 samples vs ~7000 'Happy' samples.
    Class weights penalise the loss for majority classes so the model
    learns rare emotions too.
    """
    from sklearn.utils.class_weight import compute_class_weight
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train,
    )
    cw = {i: w for i, w in enumerate(weights)}
    print("[INFO] Class weights:")
    for i, w in cw.items():
        print(f"  {EMOTION_LABELS[i]:<10}: {w:.3f}")
    return cw


# ──────────────────────────────────────────────────────────────
# STEP 5 – Build & compile model
# ──────────────────────────────────────────────────────────────
def get_compiled_model() -> tf.keras.Model:
    """
    Adam optimiser with a moderate learning rate.
    Categorical cross-entropy is the standard loss for multi-class
    one-hot classification.
    """
    model = build_emotion_cnn()
    model.compile(
        optimizer = Adam(learning_rate=LEARNING_RATE),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    model.summary()
    return model


# ──────────────────────────────────────────────────────────────
# STEP 6 – Callbacks
# ──────────────────────────────────────────────────────────────
def get_callbacks():
    """
    ModelCheckpoint  – save the best model (by val_accuracy)
    EarlyStopping    – stop if val_accuracy doesn't improve for 15 epochs
    ReduceLROnPlateau– halve LR when val_loss plateaus for 7 epochs
    CSVLogger        – write metrics to a CSV for post-training analysis
    """
    ckpt_path = os.path.join(MODEL_DIR, "emotion_model_best.keras")

    callbacks = [
        ModelCheckpoint(
            filepath       = ckpt_path,
            monitor        = "val_accuracy",
            save_best_only = True,
            verbose        = 1,
        ),
        EarlyStopping(
            monitor              = "val_accuracy",
            patience             = 15,
            restore_best_weights = True,
            verbose              = 1,
        ),
        ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 7,
            min_lr   = 1e-6,
            verbose  = 1,
        ),
        CSVLogger(os.path.join(LOG_DIR, "training_history.csv")),
    ]
    return callbacks


# ──────────────────────────────────────────────────────────────
# STEP 7 – Plot training curves
# ──────────────────────────────────────────────────────────────
def plot_history(history):
    """Save accuracy and loss curves to logs/training_curves.png."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model Loss", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(LOG_DIR, "training_curves.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[INFO] Training curves saved to '{out}'")


# ──────────────────────────────────────────────────────────────
# STEP 8 – Evaluate on test set
# ──────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test_ohe):
    """Print test accuracy and save a confusion-matrix heatmap."""
    import seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix

    print("\n[INFO] Evaluating on test set …")
    loss, acc = model.evaluate(X_test, y_test_ohe, verbose=0)
    print(f"  Test Loss    : {loss:.4f}")
    print(f"  Test Accuracy: {acc*100:.2f}%")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    y_true = np.argmax(y_test_ohe, axis=1)

    print("\n[INFO] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTION_LABELS,
                yticklabels=EMOTION_LABELS)
    plt.title("Confusion Matrix – Test Set")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    out = os.path.join(LOG_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[INFO] Confusion matrix saved to '{out}'")


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
def main():
    # 1. Load data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_data()

    # 2. One-hot encode
    y_train_ohe, y_val_ohe, y_test_ohe = encode_labels(y_train, y_val, y_test)

    # 3. Data generators with augmentation
    train_gen, val_gen = make_generators(X_train, y_train_ohe, X_val, y_val_ohe)

    # 4. Class weights
    class_weights = compute_class_weights(y_train)

    # 5. Model
    model = get_compiled_model()

    # 6. Train
    steps_per_epoch = len(X_train) // BATCH_SIZE
    print(f"\n[INFO] Starting training for up to {EPOCHS} epochs …\n")

    history = model.fit(
        train_gen,
        steps_per_epoch  = steps_per_epoch,
        epochs           = EPOCHS,
        validation_data  = val_gen,
        class_weight     = class_weights,
        callbacks        = get_callbacks(),
        verbose          = 1,
    )

    # 7. Save final model
    model.save(os.path.join(MODEL_DIR, "emotion_model.keras"))
    model.save(os.path.join(MODEL_DIR, "emotion_model.h5"))
    print(f"\n[✓] Models saved to '{MODEL_DIR}/'")

    # 8. Plots & evaluation
    plot_history(history)
    evaluate_model(model, X_test, y_test_ohe)

    print("\n[✓] Training complete!")


if __name__ == "__main__":
    main()
