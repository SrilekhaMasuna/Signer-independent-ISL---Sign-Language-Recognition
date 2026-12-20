import cv2
import numpy as np
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

NUM_FRAMES = 20
IMAGE_SIZE = 224


# ============================================================
# PERSON 2 DATASET
# ============================================================

DATASET_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp rishika videos"
)


# ============================================================
# PERSON 2 OUTPUT
# ============================================================

OUTPUT_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\frames_person2"
)


# ============================================================
# EXTRACT FRAMES FROM ONE VIDEO
# ============================================================

def extract_frames(video_path, output_folder):

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        print(f"ERROR: Could not open {video_path}")
        return False

    total_frames = int(
        video.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames < NUM_FRAMES:

        print(
            f"SKIPPED: {video_path.name} "
            f"only has {total_frames} frames"
        )

        video.release()
        return False

    # Create output folder
    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Select 20 equally spaced frames
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES,
        dtype=int
    )

    # Extract frames
    for i, frame_index in enumerate(frame_indices):

        video.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = video.read()

        if not success:

            print(
                f"ERROR reading frame "
                f"{frame_index} from "
                f"{video_path.name}"
            )

            continue

        # Resize to 224 x 224
        frame = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        # Save frame
        output_file = (
            output_folder /
            f"frame_{i + 1:03d}.jpg"
        )

        cv2.imwrite(
            str(output_file),
            frame
        )

    video.release()

    return True


# ============================================================
# PROCESS ALL PERSON 2 VIDEOS
# ============================================================

def process_person2():

    # Check dataset folder
    if not DATASET_PATH.exists():

        print("ERROR: Person 2 dataset folder not found!")
        print(DATASET_PATH)
        return

    # Supported video formats
    video_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    }

    # Find ALL videos inside mp rishika videos
    videos = [
        path
        for path in DATASET_PATH.rglob("*")
        if path.is_file()
        and path.suffix.lower() in video_extensions
    ]

    print("=" * 60)
    print("PERSON 2 FRAME EXTRACTION")
    print("=" * 60)

    print("Person 2 dataset:")
    print(DATASET_PATH)

    print(
        f"\nPerson 2 videos found: "
        f"{len(videos)}"
    )

    print("=" * 60)

    successful = 0
    failed = 0

    # Process every Person 2 video
    for number, video_path in enumerate(
        videos,
        start=1
    ):

        print(
            f"\n[{number}/{len(videos)}] "
            f"Processing: {video_path.name}"
        )

        # Get path relative to Person 2 dataset
        relative_path = (
            video_path.relative_to(
                DATASET_PATH
            )
        )

        # Video name without .mp4
        video_name = video_path.stem

        # Create output folder
        output_folder = (
            OUTPUT_PATH /
            relative_path.parent /
            video_name
        )

        # Extract frames
        success = extract_frames(
            video_path,
            output_folder
        )

        if success:

            successful += 1

            print(
                "       SUCCESS - 20 frames saved"
            )

        else:

            failed += 1

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 60)
    print("PERSON 2 EXTRACTION FINISHED")
    print("=" * 60)

    print(
        f"Person 2 videos : {len(videos)}"
    )

    print(
        f"Successful       : {successful}"
    )

    print(
        f"Skipped/failed   : {failed}"
    )

    print("\nFrames saved to:")
    print(OUTPUT_PATH)

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    process_person2()