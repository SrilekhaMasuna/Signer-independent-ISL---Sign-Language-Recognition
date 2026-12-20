import cv2
import numpy as np
import os

# --------------------------------------------------
# 1. VIDEO PATH
# --------------------------------------------------

video_path = r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp sri videos\Again\S_Again_1.mp4"


# --------------------------------------------------
# 2. OUTPUT FOLDER
# --------------------------------------------------

output_folder = r"C:\Users\srile\OneDrive\Desktop\Sign language project\test_frames"


# --------------------------------------------------
# 3. SETTINGS
# --------------------------------------------------

NUM_FRAMES = 20
IMAGE_SIZE = 224


# --------------------------------------------------
# 4. OPEN VIDEO
# --------------------------------------------------

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("ERROR: Could not open the video.")
    exit()

print("Video opened successfully!")


# --------------------------------------------------
# 5. GET VIDEO INFORMATION
# --------------------------------------------------

total_frames = int(
    video.get(cv2.CAP_PROP_FRAME_COUNT)
)

fps = video.get(
    cv2.CAP_PROP_FPS
)

duration = total_frames / fps if fps > 0 else 0


print("Total frames:", total_frames)
print("FPS:", fps)
print("Duration:", duration, "seconds")


# --------------------------------------------------
# 6. CHECK WHETHER VIDEO HAS ENOUGH FRAMES
# --------------------------------------------------

if total_frames < NUM_FRAMES:

    print(
        f"ERROR: Video has only {total_frames} frames."
    )

    video.release()
    exit()


# --------------------------------------------------
# 7. CREATE OUTPUT FOLDER
# --------------------------------------------------

os.makedirs(
    output_folder,
    exist_ok=True
)


# --------------------------------------------------
# 8. SELECT 20 FRAMES
# --------------------------------------------------

frame_indices = np.linspace(
    0,
    total_frames - 1,
    NUM_FRAMES,
    dtype=int
)


print("\nFrames selected:")

print(frame_indices)


# --------------------------------------------------
# 9. EXTRACT AND SAVE FRAMES
# --------------------------------------------------

for i, frame_index in enumerate(
    frame_indices
):

    # Move to selected frame
    video.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_index
    )

    # Read frame
    success, frame = video.read()

    if not success:

        print(
            "Could not read frame:",
            frame_index
        )

        continue


    # Resize
    frame = cv2.resize(
        frame,
        (IMAGE_SIZE, IMAGE_SIZE)
    )


    # Output filename
    output_path = os.path.join(
        output_folder,
        f"frame_{i+1:03d}.jpg"
    )


    # Save
    cv2.imwrite(
        output_path,
        frame
    )


    print(
        f"Saved frame {i+1}/20"
    )


# --------------------------------------------------
# 10. CLOSE VIDEO
# --------------------------------------------------

video.release()


print("\n--------------------------------")
print("Frame extraction completed!")
print("Frames saved to:")
print(output_folder)
print("--------------------------------")