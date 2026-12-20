from pathlib import Path
from PIL import Image


# ============================================================
# PATH
# ============================================================

FRAME_FOLDER = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\frames\Again\S_Again_1"
)


# ============================================================
# CHECK FOLDER
# ============================================================

print("=" * 60)
print("DATASET SAMPLE VERIFICATION")
print("=" * 60)

print("\nFolder:")
print(FRAME_FOLDER)


if not FRAME_FOLDER.exists():
    print("\nERROR: Folder does not exist!")
    exit()


# ============================================================
# FIND FRAMES
# ============================================================

frames = sorted(
    FRAME_FOLDER.glob("*.jpg")
)


print("\nNumber of frames:", len(frames))


# ============================================================
# CHECK EACH FRAME
# ============================================================

for frame in frames:

    try:

        image = Image.open(frame)

        print(
            f"{frame.name:20s}"
            f" size={image.size}"
            f" mode={image.mode}"
        )

    except Exception as e:

        print(
            f"ERROR reading {frame.name}: {e}"
        )


print("\nVerification complete.")