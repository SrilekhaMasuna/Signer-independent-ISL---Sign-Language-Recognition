from pathlib import Path
import pandas as pd
import random


# ============================================================
# PATHS
# ============================================================

PERSON1_VIDEO_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp sri videos"
)

PERSON2_VIDEO_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp rishika videos\Major Project Videos"
)

PERSON1_FRAMES = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\frames"
)

PERSON2_FRAMES = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\frames_person2"
)

OUTPUT_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\metadata"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(42)


# ============================================================
# LABEL NORMALIZATION
# ============================================================

LABEL_MAPPING = {

    # Person 1 → common label
    "Again": "Again",
    "Child": "Child",
    "Goodmorning": "Goodmorning",
    "Goodnight": "Goodnight",
    "Hello": "Hello",
    "Indian": "Indian",
    "Man": "Man",
    "Strong": "Strong",
    "Thankyou": "Thankyou",
    "woman": "Woman",

    # Person 2 → common label
    "Good morning": "Goodmorning",
    "Good night": "Goodnight",
    "Thank you": "Thankyou",
    "Women": "Woman",
}


LABEL_TO_ID = {
    "Again": 0,
    "Child": 1,
    "Goodmorning": 2,
    "Goodnight": 3,
    "Hello": 4,
    "Indian": 5,
    "Man": 6,
    "Strong": 7,
    "Thankyou": 8,
    "Woman": 9,
}


# ============================================================
# FIND VIDEOS
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}


def collect_videos(
    dataset_path,
    frames_path,
    person_name
):

    records = []

    for word_folder in dataset_path.iterdir():

        if not word_folder.is_dir():
            continue

        original_word = word_folder.name

        # Convert original folder name to common label
        if original_word not in LABEL_MAPPING:
            continue

        label = LABEL_MAPPING[original_word]
        label_id = LABEL_TO_ID[label]

        # Find videos
        videos = [
            file
            for file in word_folder.iterdir()
            if file.is_file()
            and file.suffix.lower()
            in VIDEO_EXTENSIONS
        ]

        for video in videos:

            video_name = video.stem

            # Corresponding extracted frame folder
            frame_folder = (
                frames_path
                / word_folder.name
                / video_name
            )

            # Check that frame folder exists
            if not frame_folder.exists():

                print(
                    "WARNING: Frame folder missing:"
                )

                print(frame_folder)

                continue

            # Count frames
            frame_files = sorted(
                frame_folder.glob("*.jpg")
            )

            # We expect 20 frames
            if len(frame_files) != 20:

                print(
                    f"WARNING: {video_name} "
                    f"has {len(frame_files)} frames"
                )

            records.append({

                "video": video_name,

                "person": person_name,

                "original_label": original_word,

                "label": label,

                "label_id": label_id,

                "frame_folder": str(
                    frame_folder
                ),

                "num_frames": len(
                    frame_files
                )
            })

    return records


# ============================================================
# COLLECT BOTH PEOPLE
# ============================================================

print("=" * 70)
print("CREATING SIGNER-INDEPENDENT DATASET")
print("=" * 70)


person1_records = collect_videos(
    PERSON1_VIDEO_PATH,
    PERSON1_FRAMES,
    "Person1"
)


person2_records = collect_videos(
    PERSON2_VIDEO_PATH,
    PERSON2_FRAMES,
    "Person2"
)


all_records = (
    person1_records +
    person2_records
)


df = pd.DataFrame(
    all_records
)


print(
    f"\nPerson 1 samples: "
    f"{len(person1_records)}"
)

print(
    f"Person 2 samples: "
    f"{len(person2_records)}"
)

print(
    f"Total samples: "
    f"{len(df)}"
)


# ============================================================
# CHECK LABELS
# ============================================================

print("\nSamples by label:")
print(
    df.groupby(
        ["person", "label"]
    ).size()
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXPERIMENT A
#
# Person 1 = TRAIN + VALIDATION
# Person 2 = TEST
# ============================================================

person1 = df[
    df["person"] == "Person1"
].copy()

person2 = df[
    df["person"] == "Person2"
].copy()


train_a = []
validation_a = []


# Split Person 1 separately for every class
for label in sorted(
    person1["label"].unique()
):

    class_data = person1[
        person1["label"] == label
    ].sample(
        frac=1,
        random_state=42
    )

    n = len(class_data)

    # 80% training
    split_index = int(
        n * 0.8
    )

    train_a.append(
        class_data.iloc[
            :split_index
        ]
    )

    validation_a.append(
        class_data.iloc[
            split_index:
        ]
    )


train_a = pd.concat(
    train_a
)

validation_a = pd.concat(
    validation_a
)

test_a = person2.copy()


train_a["split"] = "train"
validation_a["split"] = "validation"
test_a["split"] = "test"


experiment_a = pd.concat(
    [
        train_a,
        validation_a,
        test_a
    ],
    ignore_index=True
)


# ============================================================
# EXPERIMENT B
#
# Person 2 = TRAIN + VALIDATION
# Person 1 = TEST
# ============================================================

train_b = []
validation_b = []


for label in sorted(
    person2["label"].unique()
):

    class_data = person2[
        person2["label"] == label
    ].sample(
        frac=1,
        random_state=42
    )

    n = len(class_data)

    split_index = int(
        n * 0.8
    )

    train_b.append(
        class_data.iloc[
            :split_index
        ]
    )

    validation_b.append(
        class_data.iloc[
            split_index:
        ]
    )


train_b = pd.concat(
    train_b
)

validation_b = pd.concat(
    validation_b
)

test_b = person1.copy()


train_b["split"] = "train"
validation_b["split"] = "validation"
test_b["split"] = "test"


experiment_b = pd.concat(
    [
        train_b,
        validation_b,
        test_b
    ],
    ignore_index=True
)


# ============================================================
# SAVE CSV FILES
# ============================================================

experiment_a.to_csv(
    OUTPUT_PATH /
    "experiment_A.csv",
    index=False
)

experiment_b.to_csv(
    OUTPUT_PATH /
    "experiment_B.csv",
    index=False
)


# ============================================================
# SAVE INDIVIDUAL SPLITS
# ============================================================

train_a.to_csv(
    OUTPUT_PATH /
    "experiment_A_train.csv",
    index=False
)

validation_a.to_csv(
    OUTPUT_PATH /
    "experiment_A_validation.csv",
    index=False
)

test_a.to_csv(
    OUTPUT_PATH /
    "experiment_A_test.csv",
    index=False
)


train_b.to_csv(
    OUTPUT_PATH /
    "experiment_B_train.csv",
    index=False
)

validation_b.to_csv(
    OUTPUT_PATH /
    "experiment_B_validation.csv",
    index=False
)

test_b.to_csv(
    OUTPUT_PATH /
    "experiment_B_test.csv",
    index=False
)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT A")
print("=" * 70)

print(
    "\nTraining samples:",
    len(train_a)
)

print(
    "Validation samples:",
    len(validation_a)
)

print(
    "Testing samples:",
    len(test_a)
)


print("\n")
print("=" * 70)
print("EXPERIMENT B")
print("=" * 70)

print(
    "\nTraining samples:",
    len(train_b)
)

print(
    "Validation samples:",
    len(validation_b)
)

print(
    "Testing samples:",
    len(test_b)
)


print("\n")
print("=" * 70)
print("FILES CREATED")
print("=" * 70)

print(
    f"\nSaved to:\n{OUTPUT_PATH}"
)

print("\nDone!")