import cv2
import numpy as np
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

NUM_FRAMES = 20
IMAGE_SIZE = 224

# Original video dataset
DATASET_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp sri videos"
)

# Where extracted frames will be stored
OUTPUT_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\frames"
)


# ============================================================
# EXTRACT FRAMES FROM ONE VIDEO
# ============================================================

def extract_frames(video_path, output_folder):

    video = cv2.VideoCapture(str(video_path))

    # Check whether video opened
    if not video.isOpened():
        print(f"ERROR: Could not open {video_path}")
        return False

    # Get number of frames
    total_frames = int(
        video.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    # Check if video contains enough frames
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

    for i, frame_index in enumerate(frame_indices):

        # Move to selected frame
        video.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        # Read frame
        success, frame = video.read()

        if not success:
            print(
                f"ERROR reading frame "
                f"{frame_index} from "
                f"{video_path.name}"
            )
            continue

        # Resize frame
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
# PROCESS ALL VIDEOS
# ============================================================

def process_all_videos():

    # Check dataset folder
    if not DATASET_PATH.exists():

        print("ERROR: Dataset folder not found!")
        print(DATASET_PATH)
        return

    # Find all video files recursively
    video_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    }

    videos = [
        path
        for path in DATASET_PATH.rglob("*")
        if path.is_file()
        and path.suffix.lower() in video_extensions
    ]

    print("=" * 60)
    print("SIGN LANGUAGE FRAME EXTRACTION")
    print("=" * 60)

    print(f"Dataset folder:")
    print(DATASET_PATH)

    print(f"\nTotal videos found: {len(videos)}")

    print("=" * 60)

    successful = 0
    failed = 0

    # Process every video
    for number, video_path in enumerate(videos, start=1):

        print(
            f"\n[{number}/{len(videos)}] "
            f"Processing: {video_path.name}"
        )

        # Find location relative to dataset
        relative_path = video_path.relative_to(
            DATASET_PATH
        )

        # Remove video extension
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
            print("       SUCCESS - 20 frames saved")

        else:
            failed += 1

    # Final summary
    print("\n")
    print("=" * 60)
    print("FRAME EXTRACTION FINISHED")
    print("=" * 60)

    print(f"Total videos found : {len(videos)}")
    print(f"Successful         : {successful}")
    print(f"Skipped/failed     : {failed}")

    print("\nFrames saved to:")
    print(OUTPUT_PATH)

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    process_all_videos()