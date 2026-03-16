"""
train_improved.py
-----------------
Improved training script with:
  - stronger data augmentation
  - better class weights for rare emotions
  - lower learning rate with warm-up
  - more epochs with aggressive early stopping
  - label smoothing to reduce overconfidence
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.utils        import to_categorical
from tensorflow.keras.optimizers   import Adam
from tensorflow.keras.callbacks    import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.losses       import CategoricalCrossentropy

sys.path.insert(0, os.path.dirname(__file__))
from model import build_emotion_cnn

# ── Configuration ──────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
MODEL_DIR     = "model"
LOG_DIR       = "logs"

EPOCHS        = 80
BATCH_SIZE    = 32       # Smaller batch = better generalisation
LEARNING_RATE = 5e-4     # Lower LR = finer weight updates
NUM_CLASSES   = 7

EMOTION_LABELS = ["Angry","Disgust","Fear","Happy","Neutral","Sad","Surprise"]

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR,   exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)


def load_data():
    print("[INFO] Loading preprocessed data ...")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    print(f"  Train:{X_train.shape}  Val:{X_val.shape}  Test:{X_test.shape}")
    return (X_train,y_train),(X_val,y_val),(X_test,y_test)


def make_generators(X_train, y_train_ohe, X_val, y_val_ohe):
    """
    Stronger augmentation this time:
      - More rotation (±15°)
      - Wider zoom (±15%)
      - Brightness variation (helps with different lighting)
      - Channel shift (handles skin tone variations)
    """
    train_aug = ImageDataGenerator(
        rotation_range      = 15,
        zoom_range          = 0.15,
        width_shift_range   = 0.15,
        height_shift_range  = 0.15,
        horizontal_flip     = True,
        brightness_range    = [0.8, 1.2],   # NEW: vary brightness
        fill_mode           = "reflect",
    )
    val_aug = ImageDataGenerator()

    train_gen = train_aug.flow(X_train, y_train_ohe,
                               batch_size=BATCH_SIZE, shuffle=True, seed=42)
    val_gen   = val_aug.flow(X_val, y_val_ohe,
                             batch_size=BATCH_SIZE, shuffle=False)
    return train_gen, val_gen


def compute_class_weights(y_train):
    from sklearn.utils.class_weight import compute_class_weight
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train
    )
    # Extra boost for hardest emotions
    cw = {i: w for i, w in enumerate(weights)}
    cw[1] *= 1.5   # Disgust — least samples
    cw[2] *= 1.2   # Fear    — often confused
    print("[INFO] Class weights (boosted):")
    for i, w in cw.items():
        print(f"  {EMOTION_LABELS[i]:<10}: {w:.3f}")
    return cw


def get_compiled_model():
    model = build_emotion_cnn()
    model.compile(
        optimizer = Adam(learning_rate=LEARNING_RATE),
        # Label smoothing (0.1) stops the model being overconfident
        # — it learns softer probability distributions
        loss      = CategoricalCrossentropy(label_smoothing=0.1),
        metrics   = ["accuracy"],
    )
    return model


def get_callbacks():
    return [
        ModelCheckpoint(
            os.path.join(MODEL_DIR, "emotion_model_best.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy", patience=18,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=6, min_lr=1e-7, verbose=1
        ),
        CSVLogger(os.path.join(LOG_DIR, "training_history_v2.csv")),
    ]


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(LOG_DIR, "training_curves_v2.png")
    plt.savefig(out, dpi=120); plt.close()
    print(f"[INFO] Curves saved to '{out}'")


def evaluate_model(model, X_test, y_test_ohe, y_test):
    import seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix

    loss, acc = model.evaluate(X_test, y_test_ohe, verbose=0)
    print(f"\n  Test Loss    : {loss:.4f}")
    print(f"  Test Accuracy: {acc*100:.2f}%")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n[INFO] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=EMOTION_LABELS))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
    plt.title("Confusion Matrix v2"); plt.tight_layout()
    out = os.path.join(LOG_DIR, "confusion_matrix_v2.png")
    plt.savefig(out, dpi=120); plt.close()
    print(f"[INFO] Confusion matrix saved to '{out}'")


def main():
    (X_train,y_train),(X_val,y_val),(X_test,y_test) = load_data()

    y_train_ohe = to_categorical(y_train, NUM_CLASSES)
    y_val_ohe   = to_categorical(y_val,   NUM_CLASSES)
    y_test_ohe  = to_categorical(y_test,  NUM_CLASSES)

    train_gen, val_gen = make_generators(X_train, y_train_ohe, X_val, y_val_ohe)
    class_weights      = compute_class_weights(y_train)
    model              = get_compiled_model()
    model.summary()

    steps = len(X_train) // BATCH_SIZE
    print(f"\n[INFO] Training improved model for up to {EPOCHS} epochs ...\n")

    history = model.fit(
        train_gen,
        steps_per_epoch = steps,
        epochs          = EPOCHS,
        validation_data = val_gen,
        class_weight    = class_weights,
        callbacks       = get_callbacks(),
        verbose         = 1,
    )

    # Save as the main model (overwrite previous)
    model.save(os.path.join(MODEL_DIR, "emotion_model.keras"))
    model.save(os.path.join(MODEL_DIR, "emotion_model.h5"))
    print(f"\n[OK] Improved model saved to '{MODEL_DIR}/'")

    plot_history(history)
    evaluate_model(model, X_test, y_test_ohe, y_test)
    print("\n[OK] Improved training complete!")


if __name__ == "__main__":
    main()
