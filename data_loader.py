import os
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = (224, 224)
SEQUENCE_LENGTH = 20
NUM_CLASSES = 10

BATCH_SIZE = 4


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_PATH = r"C:\Users\srile\OneDrive\Desktop\Sign language project"

METADATA_PATH = os.path.join(
    PROJECT_PATH,
    "metadata"
)


# ============================================================
# LOAD CSV
# ============================================================

def load_metadata(csv_file):

    csv_path = os.path.join(
        METADATA_PATH,
        csv_file
    )

    df = pd.read_csv(csv_path)

    print("\nLoaded:", csv_file)
    print("Number of samples:", len(df))

    return df


# ============================================================
# LOAD ONE VIDEO
# ============================================================

def load_video_frames(frame_folder):

    frame_files = sorted(
        [
            os.path.join(
                frame_folder,
                file
            )
            for file in os.listdir(frame_folder)
            if file.lower().endswith(".jpg")
        ]
    )

    # Make sure we have exactly 20 frames
    if len(frame_files) != SEQUENCE_LENGTH:

        raise ValueError(
            f"Expected {SEQUENCE_LENGTH} frames, "
            f"but found {len(frame_files)} "
            f"in {frame_folder}"
        )

    frames = []

    for frame_path in frame_files:

        image = tf.keras.utils.load_img(
            frame_path,
            target_size=IMAGE_SIZE
        )

        image = tf.keras.utils.img_to_array(
            image
        )

        # Normalize pixel values
        image = image / 255.0

        frames.append(image)

    frames = np.array(
        frames,
        dtype=np.float32
    )

    return frames


# ============================================================
# TEST DATA LOADER
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TESTING DATA LOADER")
    print("=" * 70)

    # --------------------------------------------------------
    # Load Experiment A training metadata
    # --------------------------------------------------------

    df = load_metadata(
        "experiment_A_train.csv"
    )

    # --------------------------------------------------------
    # Take first sample
    # --------------------------------------------------------

    sample = df.iloc[0]

    print("\nFirst sample:")
    print(sample)

    # --------------------------------------------------------
    # Load its frames
    # --------------------------------------------------------

    frames = load_video_frames(
        sample["frame_folder"]
    )

    # --------------------------------------------------------
    # Display shape
    # --------------------------------------------------------

    print("\nLoaded frame sequence shape:")
    print(frames.shape)

    print("\nExpected:")
    print(
        f"({SEQUENCE_LENGTH}, "
        f"{IMAGE_SIZE[0]}, "
        f"{IMAGE_SIZE[1]}, "
        f"3)"
    )

    print("\nLabel:")
    print(sample["label"])

    print("\nLabel ID:")
    print(sample["label_id"])

    print("\nMinimum pixel value:")
    print(frames.min())

    print("\nMaximum pixel value:")
    print(frames.max())

    print("\nData loader test complete.")