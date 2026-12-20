from pathlib import Path
from collections import Counter


# ============================================================
# DATASET PATHS
# ============================================================

PERSON1_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp sri videos"
)

PERSON2_PATH = Path(
    r"C:\Users\srile\OneDrive\Desktop\Sign language project\dataset\mp rishika videos\Major Project Videos"
)


# ============================================================
# GET VIDEO COUNTS
# ============================================================

def get_video_counts(dataset_path):

    counts = Counter()

    video_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    }

    if not dataset_path.exists():

        print(
            f"ERROR: Folder not found:\n{dataset_path}"
        )

        return counts

    # Look at each word folder
    for word_folder in dataset_path.iterdir():

        if not word_folder.is_dir():
            continue

        # Count videos inside this word folder
        videos = [
            file
            for file in word_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in video_extensions
        ]

        # Only include folders containing videos
        if len(videos) > 0:

            counts[word_folder.name] = len(videos)

    return counts


# ============================================================
# GET COUNTS
# ============================================================

person1_counts = get_video_counts(
    PERSON1_PATH
)

person2_counts = get_video_counts(
    PERSON2_PATH
)


# ============================================================
# DISPLAY PERSON 1
# ============================================================

print("=" * 70)
print("SIGN LANGUAGE DATASET SUMMARY")
print("=" * 70)

print("\nPERSON 1")
print("-" * 40)

person1_total = 0

for word, count in sorted(
    person1_counts.items()
):

    print(
        f"{word:<25} {count:>5} videos"
    )

    person1_total += count

print(
    f"\nTotal Person 1 videos: "
    f"{person1_total}"
)


# ============================================================
# DISPLAY PERSON 2
# ============================================================

print("\n\nPERSON 2")
print("-" * 40)

person2_total = 0

for word, count in sorted(
    person2_counts.items()
):

    print(
        f"{word:<25} {count:>5} videos"
    )

    person2_total += count

print(
    f"\nTotal Person 2 videos: "
    f"{person2_total}"
)


# ============================================================
# COMPARISON
# ============================================================

print("\n\nCOMPARISON")
print("-" * 40)

all_words = sorted(
    set(person1_counts.keys()) |
    set(person2_counts.keys())
)

for word in all_words:

    p1 = person1_counts.get(
        word,
        0
    )

    p2 = person2_counts.get(
        word,
        0
    )

    print(
        f"{word:<25} "
        f"Person 1: {p1:>3}    "
        f"Person 2: {p2:>3}"
    )


print("\n" + "=" * 70)