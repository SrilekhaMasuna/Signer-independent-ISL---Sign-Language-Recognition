import os
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# SETTINGS
# ============================================================

PROJECT_PATH = "/mnt/c/Users/srile/OneDrive/Desktop/Sign language project"

METADATA_PATH = os.path.join(
    PROJECT_PATH,
    "metadata"
)

IMAGE_SIZE = (112, 112)

SEQUENCE_LENGTH = 20

BATCH_SIZE = 4


# ============================================================
# VIDEO DATA GENERATOR
# ============================================================

class SignLanguageGenerator(
    tf.keras.utils.Sequence
):

    def __init__(
        self,
        dataframe,
        batch_size=BATCH_SIZE,
        shuffle=True
    ):

        self.df = dataframe.reset_index(
            drop=True
        )

        self.batch_size = batch_size

        self.shuffle = shuffle

        self.indexes = np.arange(
            len(self.df)
        )

        self.on_epoch_end()


    # --------------------------------------------------------
    # Number of batches
    # --------------------------------------------------------

    def __len__(self):

        return int(
            np.ceil(
                len(self.df) /
                self.batch_size
            )
        )


    # --------------------------------------------------------
    # Called for each batch
    # --------------------------------------------------------

    def __getitem__(self, index):

        # Get indexes for this batch

        batch_indexes = self.indexes[
            index * self.batch_size:
            (index + 1) * self.batch_size
        ]

        batch_df = self.df.iloc[
            batch_indexes
        ]


        # Create arrays

        X = np.zeros(
            (
                len(batch_df),
                SEQUENCE_LENGTH,
                IMAGE_SIZE[0],
                IMAGE_SIZE[1],
                3
            ),
            dtype=np.float32
        )

        y = np.zeros(
            len(batch_df),
            dtype=np.int32
        )


        # ----------------------------------------------------
        # Load each video
        # ----------------------------------------------------

        for i, (_, row) in enumerate(
            batch_df.iterrows()
        ):

            frame_folder = row[
                "frame_folder"
            ]

            label_id = int(
                row["label_id"]
            )


            # Get frame files

            frame_files = sorted(
                [
                    os.path.join(
                        frame_folder,
                        file
                    )
                    for file in os.listdir(
                        frame_folder
                    )
                    if file.lower().endswith(
                        ".jpg"
                    )
                ]
            )


            # Make sure there are 20 frames

            if len(frame_files) != SEQUENCE_LENGTH:

                raise ValueError(
                    f"Expected {SEQUENCE_LENGTH} "
                    f"frames but found "
                    f"{len(frame_files)} in:\n"
                    f"{frame_folder}"
                )


            # ------------------------------------------------
            # Load 20 frames
            # ------------------------------------------------

            for j, frame_path in enumerate(
                frame_files
            ):

                image = tf.keras.utils.load_img(
                    frame_path,
                    target_size=IMAGE_SIZE
                )

                image = tf.keras.utils.img_to_array(
                    image
                )

                # Normalize 0-255 → 0-1

                image = image / 255.0

                X[i, j] = image


            # Label

            y[i] = label_id


        return X, y


    # --------------------------------------------------------
    # Shuffle after every epoch
    # --------------------------------------------------------

    def on_epoch_end(self):

        if self.shuffle:

            np.random.shuffle(
                self.indexes
            )


# ============================================================
# TEST GENERATOR
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TESTING TRAINING DATA GENERATOR")
    print("=" * 70)


    # --------------------------------------------------------
    # Load training metadata
    # --------------------------------------------------------

    csv_path = os.path.join(
        METADATA_PATH,
        "experiment_A_train.csv"
    )

    df = pd.read_csv(
        csv_path
    )

    print(
        "\nTotal training samples:",
        len(df)
    )


    # --------------------------------------------------------
    # Create generator
    # --------------------------------------------------------

    generator = SignLanguageGenerator(
        df,
        batch_size=4,
        shuffle=False
    )


    print(
        "Number of batches:",
        len(generator)
    )


    # --------------------------------------------------------
    # Load first batch
    # --------------------------------------------------------

    X, y = generator[0]


    # --------------------------------------------------------
    # Display information
    # --------------------------------------------------------

    print("\nFirst batch loaded successfully.")

    print("\nX shape:")
    print(X.shape)

    print("\ny shape:")
    print(y.shape)

    print("\nExpected X shape:")
    print(
        "(1, 20, 112, 112, 3)"
    )

    print("\nExpected y shape:")
    print(
        "(4,)"
    )


    print("\nLabels in first batch:")

    print(y)


    print("\nMinimum pixel value:")
    print(X.min())


    print("\nMaximum pixel value:")
    print(X.max())


    print("\nData generator test complete.")
