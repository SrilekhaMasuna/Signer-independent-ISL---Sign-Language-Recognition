import os
import pandas as pd
import tensorflow as tf

from train_generator import SignLanguageGenerator
from build_model import build_cnn_lstm_model


# ============================================================
# SETTINGS
# ============================================================

PROJECT_PATH = "/mnt/c/Users/srile/OneDrive/Desktop/Sign language project"

METADATA_PATH = os.path.join(
    PROJECT_PATH,
    "metadata"
)

MODEL_PATH = os.path.join(
    PROJECT_PATH,
    "models_gpu"
)

BATCH_SIZE = 1
EPOCHS = 30


# Create model folder

os.makedirs(
    MODEL_PATH,
    exist_ok=True
)


# ============================================================
# LOAD CSV
# ============================================================

def load_csv(filename):

    path = os.path.join(
        METADATA_PATH,
        filename
    )

    df = pd.read_csv(path)

    return df


# ============================================================
# TRAIN ONE EXPERIMENT
# ============================================================

def train_experiment(
    experiment_name,
    train_csv,
    validation_csv,
    test_csv
):

    print("\n")
    print("=" * 70)
    print(experiment_name)
    print("=" * 70)


    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    train_df = load_csv(
        train_csv
    )

    validation_df = load_csv(
        validation_csv
    )

    test_df = load_csv(
        test_csv
    )


    print("\nTraining samples:",
          len(train_df))

    print("Validation samples:",
          len(validation_df))

    print("Testing samples:",
          len(test_df))


    # --------------------------------------------------------
    # Create generators
    # --------------------------------------------------------

    train_generator = SignLanguageGenerator(
        train_df,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_generator = SignLanguageGenerator(
        validation_df,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_generator = SignLanguageGenerator(
        test_df,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_cnn_lstm_model()


    # --------------------------------------------------------
    # Compile model
    # --------------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )


    print("\nModel compiled successfully.")


    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    best_model_path = os.path.join(
        MODEL_PATH,
        experiment_name + "_best.keras"
    )

    final_model_path = os.path.join(
        MODEL_PATH,
        experiment_name + "_final.keras"
    )


    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        best_model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )


    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=7,
        mode="max",
        restore_best_weights=True,
        verbose=1
    )


    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.000001,
        verbose=1
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nStarting training...")

    history = model.fit(
        train_generator,

        validation_data=validation_generator,

        epochs=EPOCHS,

        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr
        ]
    )


    # --------------------------------------------------------
    # SAVE FINAL MODEL
    # --------------------------------------------------------

    model.save(
        final_model_path
    )

    print("\nFinal model saved to:")
    print(final_model_path)


    # --------------------------------------------------------
    # TEST MODEL
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TESTING MODEL")
    print("=" * 70)


    test_loss, test_accuracy = model.evaluate(
        test_generator,
        verbose=1
    )


    print("\nTest Loss:")
    print(test_loss)

    print("\nTest Accuracy:")
    print(test_accuracy)

    print(
        "\nTest Accuracy (%):",
        test_accuracy * 100
    )


    return history


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SIGNER-INDEPENDENT SIGN LANGUAGE RECOGNITION")
    print("=" * 70)


    # ========================================================
    # EXPERIMENT A
    # Person 1 → Training + Validation
    # Person 2 → Testing
    # ========================================================

    history_A = train_experiment(

        experiment_name="experiment_A",

        train_csv="experiment_A_train.csv",

        validation_csv="experiment_A_validation.csv",

        test_csv="experiment_A_test.csv"
    )


    # ========================================================
    # EXPERIMENT B
    # Person 2 → Training + Validation
    # Person 1 → Testing
    # ========================================================

    history_B = train_experiment(

        experiment_name="experiment_B",

        train_csv="experiment_B_train.csv",

        validation_csv="experiment_B_validation.csv",

        test_csv="experiment_B_test.csv"
    )


    print("\n")
    print("=" * 70)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 70)