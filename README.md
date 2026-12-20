# Signer-Independent Indian Sign Language Recognition Using CNN

## Overview

This project focuses on recognizing isolated Indian Sign Language (ISL) words using a Convolutional Neural Network (CNN). A custom dataset was created by recording sign language videos from two different signers.

OpenCV was used to extract image frames from the recorded videos. These frames were processed and used to train and evaluate a CNN-based image classification model.

The project investigates signer-independent recognition by training the model using one signer and testing it on a different, previously unseen signer.

## Objectives

- Develop a CNN-based model to recognize 10 isolated ISL words.
- Create a custom image dataset from recorded sign language videos.
- Evaluate model performance across different signers.
- Study the model's ability to generalize to unseen signers.

## Dataset

A custom dataset was created by the project team using recordings from two signers.

The dataset contains the following 10 ISL words:

1. Again
2. Child
3. Good Morning
4. Good Night
5. Hello
6. Indian
7. Man
8. Strong
9. Thank You
10. Woman

The dataset contains 538 labelled video samples:
- Signer 1: 323 samples
- Signer 2: 215 samples

**Note:** The original videos, extracted image frames, and private metadata are not included in this public repository to protect the privacy of the signers.

## Technologies Used

- Python
- OpenCV
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Methodology

1. **Dataset Collection:** Recorded ISL videos for 10 isolated words using two signers.
2. **Frame Extraction:** Used OpenCV to extract image frames from the recorded videos.
3. **Data Preparation:** Organized extracted frames and prepared metadata for training and evaluation.
4. **CNN Development:** Designed a CNN with three convolutional blocks, max-pooling layers, a fully connected layer, dropout, and a softmax output layer.
5. **Model Training:** Trained the model using signer-specific training and validation data.
6. **Evaluation:** Conducted two experiments to evaluate recognition on an unseen signer.

The model processes individual RGB image frames rather than complete video sequences. It does not explicitly learn temporal information across frames.

## Signer-Independent Experiments

Two experiments were conducted:

| Experiment | Training and validation | Testing |
|---|---|---|
| A | Signer 1 | Signer 2 |
| B | Signer 2 | Signer 1 |

This approach ensures that the test signer is not included in the corresponding training or validation data.

## Results

GPU evaluation using 112 × 112 input images:

| Experiment | Test Accuracy | Macro F1-Score |
|---|---:|---:|
| A: Signer 1 → Signer 2 | 17.21% | 0.11 |
| B: Signer 2 → Signer 1 | 16.41% | 0.07 |

The results indicate that the current model has difficulty generalizing to previously unseen signers. The experiments highlight the challenges of signer-independent ISL recognition using a limited, frame-based dataset.

## Project Structure

```text
Sign language project/
│
├── analyze_results.py
├── build_model.py
├── create_dataset_splits.py
├── data_loader.py
├── dataset_summary.py
├── extract_all_frames.py
├── extract_person2_frames.py
├── test_extract.py
├── train_generator.py
├── train_model.py
├── verify_dataset.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

The dataset, extracted frames, metadata, trained models, and local backups are intentionally excluded from this repository.

## Installation

1. Clone the repository:

```bash
git clone <your-repository-url>
```

2. Navigate to the project directory:

```bash
cd <repository-folder>
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Availability

The custom dataset is not publicly distributed in this repository because it contains recordings and images of the project contributors.

Consequently, running the complete training and evaluation pipeline requires access to the original dataset and the corresponding metadata files.

## Future Improvements

- Increase the size and diversity of the dataset.
- Improve recognition across different signers.
- Explore temporal deep learning architectures for video-based recognition.
- Investigate data augmentation and other techniques to improve generalization.

## Authors

Masuna Srilekha
Nomula Rishika

Developed collaboratively as an Indian Sign Language recognition project using Computer Vision and Deep Learning.