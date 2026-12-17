
import os
import cv2
import mediapipe as mp
import pickle
import numpy as np

from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATASET_DIR = Path(r"sign language\archive\asl_alphabet_train\asl_alphabet_train")

MODEL_PATH = r"sign language\hand_landmarker.task"

OUTPUT_FILE = r"sign language\data.pickle"

# Use 100 initially for testing.
# Change to None to process the entire dataset.
MAX_IMAGES_PER_CLASS = 100


# --------------------------------------------------
# 2. MEDIAPIPE INITIALIZATION
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5
)


# --------------------------------------------------
# 3. FEATURE EXTRACTION
# --------------------------------------------------

def extract_landmarks(hand_landmarks):

    coordinates = []

    for landmark in hand_landmarks:

        coordinates.append([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    coordinates = np.array(coordinates, dtype=np.float32)

    # Use wrist landmark as the origin
    wrist = coordinates[0].copy()

    coordinates = coordinates - wrist

    # Normalize based on hand size
    x_range = np.ptp(coordinates[:, 0])
    y_range = np.ptp(coordinates[:, 1])

    scale = max(x_range, y_range, 1e-6)

    coordinates = coordinates / scale

    # 21 landmarks * 3 coordinates = 63 features
    return coordinates.flatten().tolist()


# --------------------------------------------------
# 4. DATASET CREATION
# --------------------------------------------------

data = []
labels = []

processed_images = 0
skipped_images = 0


if not DATASET_DIR.is_dir():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_DIR.resolve()}"
    )

if not Path(MODEL_PATH).is_file():
    raise FileNotFoundError(
        f"MediaPipe model not found: {MODEL_PATH}"
    )


class_dirs = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)
print("Dataset directory:", DATASET_DIR.resolve())

print("\nClass directories found:")
for folder in class_dirs:
    print(folder.name)

    if folder.is_dir():
        print("  Contents:", list(folder.iterdir())[:3])

if not class_dirs:
    raise RuntimeError("No class folders found in dataset directory.")


# --------------------------------------------------
# 5. PROCESS EACH CLASS
# --------------------------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    for class_folder in class_dirs:

        label = class_folder.name

        print(f"\nProcessing class: {label}")

        image_paths = sorted(
            path for path in class_folder.iterdir()
            if path.suffix.lower() in
            [".jpg", ".jpeg", ".png"]
        )

        if MAX_IMAGES_PER_CLASS is not None:
            image_paths = image_paths[:MAX_IMAGES_PER_CLASS]

        class_count = 0

        for img_path in image_paths:

            # Read image
            img = cv2.imread(str(img_path))

            if img is None:
                skipped_images += 1
                continue

            # BGR -> RGB
            img_rgb = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            # Convert to MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=img_rgb
            )

            # Detect hand
            result = landmarker.detect(mp_image)

            if not result.hand_landmarks:
                skipped_images += 1
                continue

            # Extract first detected hand
            hand_landmarks = result.hand_landmarks[0]

            # Extract normalized coordinates
            features = extract_landmarks(hand_landmarks)

            data.append(features)
            labels.append(label)

            processed_images += 1
            class_count += 1

        print(f"  Extracted: {class_count}")


# --------------------------------------------------
# 6. SAVE DATASET USING PICKLE
# --------------------------------------------------

dataset = {
    "data": data,
    "labels": labels
}

with open(OUTPUT_FILE, "wb") as file:
    pickle.dump(dataset, file)


# --------------------------------------------------
# 7. DATASET SUMMARY
# --------------------------------------------------

print("\n========== DATASET SUMMARY ==========")

print("Processed images:", processed_images)
print("Skipped images:", skipped_images)

print("Total features:", len(data))
print("Total labels:", len(labels))

if data:
    print("Features per image:", len(data[0]))
    print("Unique classes:", sorted(set(labels)))

print("Saved to:", OUTPUT_FILE)
