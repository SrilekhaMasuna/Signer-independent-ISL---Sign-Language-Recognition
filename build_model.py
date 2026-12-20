import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import models


# ============================================================
# SETTINGS
# ============================================================

IMAGE_HEIGHT = 112
IMAGE_WIDTH = 112
CHANNELS = 3

SEQUENCE_LENGTH = 20
NUM_CLASSES = 10


# ============================================================
# CNN + LSTM MODEL
# ============================================================

def build_cnn_lstm_model():

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    inputs = layers.Input(
        shape=(
            SEQUENCE_LENGTH,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            CHANNELS
        )
    )

    # --------------------------------------------------------
    # CNN
    #
    # TimeDistributed means:
    # Apply the same CNN to each of the 20 frames.
    # --------------------------------------------------------

    x = layers.TimeDistributed(
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        )
    )(inputs)

    x = layers.TimeDistributed(
        layers.MaxPooling2D(
            (2, 2)
        )
    )(x)

    x = layers.TimeDistributed(
        layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        )
    )(x)

    x = layers.TimeDistributed(
        layers.MaxPooling2D(
            (2, 2)
        )
    )(x)

    x = layers.TimeDistributed(
        layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        )
    )(x)

    x = layers.TimeDistributed(
        layers.MaxPooling2D(
            (2, 2)
        )
    )(x)

    # --------------------------------------------------------
    # Convert CNN feature maps to feature vectors
    # --------------------------------------------------------

    x = layers.TimeDistributed(
        layers.GlobalAveragePooling2D()
    )(x)

    # --------------------------------------------------------
    # LSTM
    #
    # Learns the movement across the 20 frames.
    # --------------------------------------------------------

    x = layers.LSTM(
        128,
        return_sequences=False
    )(x)

    # --------------------------------------------------------
    # Dropout
    # --------------------------------------------------------

    x = layers.Dropout(
        0.5
    )(x)

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = models.Model(
        inputs=inputs,
        outputs=outputs
    )

    return model


# ============================================================
# CREATE MODEL
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("BUILDING CNN + LSTM MODEL")
    print("=" * 70)

    model = build_cnn_lstm_model()

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # --------------------------------------------------------
    # Display model
    # --------------------------------------------------------

    model.summary()

    print("\nModel created successfully!")

    print("\nInput shape:")
    print(model.input_shape)

    print("\nOutput shape:")
    print(model.output_shape)

    print("\nNumber of classes:")
    print(NUM_CLASSES)