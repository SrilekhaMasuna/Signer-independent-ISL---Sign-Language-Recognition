import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# ==============================================================
# SETTINGS
# ==============================================================

BASE_DIR = r"C:\Users\srile\OneDrive\Desktop\Sign language project"

MODEL_DIR = os.path.join(BASE_DIR, "models")
METADATA_DIR = os.path.join(BASE_DIR, "metadata")

IMAGE_SIZE = (224, 224)
NUM_FRAMES = 20

# ==============================================================
# LOAD ONE VIDEO
# ==============================================================

def load_video_frames(frame_folder):

    frames = []

    for i in range(1, NUM_FRAMES + 1):

        frame_path = os.path.join(
            frame_folder,
            f"frame_{i:03d}.jpg"
        )

        image = tf.keras.utils.load_img(
            frame_path,
            target_size=IMAGE_SIZE
        )

        image = tf.keras.utils.img_to_array(image)
        image = image / 255.0

        frames.append(image)

    return np.array(frames, dtype=np.float32)


# ==============================================================
# ANALYZE ONE EXPERIMENT
# ==============================================================

def analyze_experiment(experiment_name):

    print("\n")
    print("=" * 70)
    print(f"ANALYZING {experiment_name}")
    print("=" * 70)

    model_path = os.path.join(
        MODEL_DIR,
        f"{experiment_name}_final.keras"
    )

    test_csv = os.path.join(
        METADATA_DIR,
        f"{experiment_name}_test.csv"
    )

    print("\nLoading model:")
    print(model_path)

    model = tf.keras.models.load_model(model_path)

    print("Model loaded successfully.")

    # ----------------------------------------------------------
    # LOAD TEST DATA
    # ----------------------------------------------------------

    df = pd.read_csv(test_csv)

    print("\nTest samples:", len(df))

    # ----------------------------------------------------------
    # LABEL NAMES
    # ----------------------------------------------------------

    label_mapping = (
        df[["label_id", "label"]]
        .drop_duplicates()
        .sort_values("label_id")
    )

    class_names = label_mapping["label"].tolist()

    print("\nClasses:")

    for i, name in enumerate(class_names):
        print(f"{i}: {name}")

    # ----------------------------------------------------------
    # PREDICTIONS
    # ----------------------------------------------------------

    y_true = []
    y_pred = []

    print("\nGenerating predictions...")
    print("This may take a few minutes.")

    for index, row in df.iterrows():

        if index % 20 == 0:
            print(
                f"Processing {index + 1}/{len(df)}"
            )

        try:

            frames = load_video_frames(
                row["frame_folder"]
            )

            # Add batch dimension
            frames = np.expand_dims(frames, axis=0)

            prediction = model.predict(
                frames,
                verbose=0
            )

            predicted_class = np.argmax(
                prediction[0]
            )

            y_true.append(
                int(row["label_id"])
            )

            y_pred.append(
                predicted_class
            )

        except Exception as e:

            print(
                f"\nERROR processing sample {index}:"
            )

            print(
                row["frame_folder"]
            )

            print(e)

    # ----------------------------------------------------------
    # ACCURACY
    # ----------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    print("\n")
    print("=" * 70)
    print(f"{experiment_name} RESULTS")
    print("=" * 70)

    print("\nAccuracy:")
    print(accuracy)

    print("\nAccuracy (%):")
    print(accuracy * 100)

    # ----------------------------------------------------------
    # CLASSIFICATION REPORT
    # ----------------------------------------------------------

    print("\n")
    print("CLASSIFICATION REPORT")
    print("=" * 70)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    print(report)

    # Save report
    report_path = os.path.join(
        BASE_DIR,
        f"{experiment_name}_classification_report.txt"
    )

    with open(report_path, "w") as f:

        f.write(
            f"{experiment_name} Classification Report\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(
            f"Accuracy: {accuracy * 100:.2f}%\n\n"
        )

        f.write(report)

    # ----------------------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    print("\nConfusion Matrix:")
    print(cm)

    # ----------------------------------------------------------
    # PLOT CONFUSION MATRIX
    # ----------------------------------------------------------

    plt.figure(figsize=(10, 8))

    plt.imshow(cm)

    plt.title(
        f"{experiment_name} - Confusion Matrix"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(class_names)),
        class_names
    )

    # Display numbers
    for i in range(len(class_names)):

        for j in range(len(class_names)):

            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    cm_path = os.path.join(
        BASE_DIR,
        f"{experiment_name}_confusion_matrix.png"
    )

    plt.savefig(
        cm_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("\nConfusion matrix saved to:")
    print(cm_path)

    print("\nClassification report saved to:")
    print(report_path)

    return accuracy


# ==============================================================
# MAIN
# ==============================================================

print("=" * 70)
print("SIGN LANGUAGE MODEL ANALYSIS")
print("=" * 70)

accuracy_A = analyze_experiment(
    "experiment_A"
)

accuracy_B = analyze_experiment(
    "experiment_B"
)

print("\n")
print("=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

print(
    f"\nExperiment A Accuracy: "
    f"{accuracy_A * 100:.2f}%"
)

print(
    f"Experiment B Accuracy: "
    f"{accuracy_B * 100:.2f}%"
)

print("\nAnalysis complete.")