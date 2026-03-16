"""
model.py
--------
Defines the CNN architecture for emotion classification.

Input:  48×48 grayscale images   → shape (batch, 48, 48, 1)
Output: softmax probabilities     → shape (batch, 7)

Architecture overview
─────────────────────
Block 1  Conv(32)  → BN → ReLU → Conv(32)  → BN → ReLU → MaxPool → Dropout(0.25)
Block 2  Conv(64)  → BN → ReLU → Conv(64)  → BN → ReLU → MaxPool → Dropout(0.25)
Block 3  Conv(128) → BN → ReLU → Conv(128) → BN → ReLU → MaxPool → Dropout(0.25)
Head     Flatten → Dense(512) → BN → ReLU → Dropout(0.50)
         → Dense(256) → BN → ReLU → Dropout(0.50)
         → Dense(7, softmax)

Why this architecture?
  • Stacked 3×3 convolutions build increasingly complex feature detectors
    (edges → shapes → facial features).
  • Batch Normalisation after every conv speeds up training and reduces
    sensitivity to weight initialisation.
  • MaxPooling halves spatial dimensions, reducing computation and adding
    translational invariance.
  • Dropout prevents co-adaptation of neurons (regularisation).
  • Two large Dense layers give the classifier enough capacity to combine
    the spatial features into emotion logits.
"""

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Conv2D, BatchNormalization, Activation,
    MaxPooling2D, Dropout, Flatten, Dense,
)
from tensorflow.keras.regularizers import l2


IMG_SIZE    = 48
NUM_CLASSES = 7
L2_REG      = 1e-4   # Small L2 weight-decay on conv kernels


def build_emotion_cnn(
    input_shape: tuple = (IMG_SIZE, IMG_SIZE, 1),
    num_classes: int   = NUM_CLASSES,
) -> Model:
    """
    Returns a compiled Keras Model ready for training.

    Parameters
    ----------
    input_shape : (H, W, C)  – default (48, 48, 1)
    num_classes : int        – default 7

    Returns
    -------
    model : tf.keras.Model
    """

    inputs = Input(shape=input_shape, name="input_image")

    # ── Block 1 ─────────────────────────────────────────────────
    # First pair of convolutions learns low-level features:
    # edges, corners, simple textures.
    x = Conv2D(32, (3, 3), padding="same", kernel_regularizer=l2(L2_REG),
               name="conv1_1")(inputs)
    x = BatchNormalization(name="bn1_1")(x)
    x = Activation("relu")(x)

    x = Conv2D(32, (3, 3), padding="same", kernel_regularizer=l2(L2_REG),
               name="conv1_2")(x)
    x = BatchNormalization(name="bn1_2")(x)
    x = Activation("relu")(x)

    x = MaxPooling2D((2, 2), name="pool1")(x)   # 48→24
    x = Dropout(0.25, name="drop1")(x)

    # ── Block 2 ─────────────────────────────────────────────────
    # Deeper feature maps detect facial parts:
    # eyes, mouth corners, eyebrow shapes.
    x = Conv2D(64, (3, 3), padding="same", kernel_regularizer=l2(L2_REG),
               name="conv2_1")(x)
    x = BatchNormalization(name="bn2_1")(x)
    x = Activation("relu")(x)

    x = Conv2D(64, (3, 3), padding="same", kernel_regularizer=l2(L2_REG),
               name="conv2_2")(x)
    x = BatchNormalization(name="bn2_2")(x)
    x = Activation("relu")(x)

    x = MaxPooling2D((2, 2), name="pool2")(x)   # 24→12
    x = Dropout(0.25, name="drop2")(x)

    # ── Block 3 ─────────────────────────────────────────────────
    # High-level features: combinations of facial landmarks
    # that characterise each emotion.
    x = Conv2D(128, (3, 3), padding="same", kernel_regularizer=l2(L2_REG),
               name="conv3_1")(x)
    x = BatchNormalization(name="bn3_1")(x)
    x = Activation("relu")(x)

    x = Conv2D(128, (3, 3), padding="same", kernel_regularizer=l2(L2_REG),
               name="conv3_2")(x)
    x = BatchNormalization(name="bn3_2")(x)
    x = Activation("relu")(x)

    x = MaxPooling2D((2, 2), name="pool3")(x)   # 12→6
    x = Dropout(0.25, name="drop3")(x)

    # ── Classifier head ─────────────────────────────────────────
    # Flatten spatial maps into a vector, then use Dense layers
    # to learn non-linear combinations of all features.
    x = Flatten(name="flatten")(x)

    x = Dense(512, name="fc1")(x)
    x = BatchNormalization(name="bn_fc1")(x)
    x = Activation("relu")(x)
    x = Dropout(0.50, name="drop_fc1")(x)

    x = Dense(256, name="fc2")(x)
    x = BatchNormalization(name="bn_fc2")(x)
    x = Activation("relu")(x)
    x = Dropout(0.50, name="drop_fc2")(x)

    # Softmax output: probabilities for each of the 7 emotions
    outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="EmotionCNN")
    return model


if __name__ == "__main__":
    # Quick test: print model summary
    m = build_emotion_cnn()
    m.summary()
    print(f"\n[✓] Total parameters: {m.count_params():,}")
