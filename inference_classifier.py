
import pickle
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. LOAD TRAINED CLASSIFIER
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent\

MEDIAPIPE_MODEL_PATH = BASE_DIR / "hand_landmarker.task"

MODEL_PATH = BASE_DIR / "model.p"

with open(MODEL_PATH, "rb") as file:
    model_dict = pickle.load(file)

model = model_dict["model"]


# --------------------------------------------------
# 2. WEBCAM
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Try camera index 1 or 2.")


# --------------------------------------------------
# 3. MEDIAPIPE INITIALIZATION
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MEDIAPIPE_MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5
)


# --------------------------------------------------
# 4. HAND CONNECTIONS FOR DRAWING
# --------------------------------------------------

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# --------------------------------------------------
# 5. FEATURE EXTRACTION
# --------------------------------------------------

def extract_landmarks(hand_landmarks):

    coordinates = []

    for landmark in hand_landmarks:

        coordinates.append([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    coordinates = np.array(
        coordinates,
        dtype=np.float32
    )

    # Wrist as origin
    wrist = coordinates[0].copy()

    coordinates = coordinates - wrist

    # Normalize based on hand size
    x_range = np.ptp(coordinates[:, 0])
    y_range = np.ptp(coordinates[:, 1])

    scale = max(x_range, y_range, 1e-6)

    coordinates = coordinates / scale

    return coordinates.flatten().tolist()


# --------------------------------------------------
# 6. DRAW HAND LANDMARKS
# --------------------------------------------------

def draw_landmarks(frame, hand_landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in hand_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 0, 0),
            2
        )


# --------------------------------------------------
# 7. REAL-TIME INFERENCE
# --------------------------------------------------

frame_index = 0

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        frame_index += 1

        # BGR -> RGB
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame_rgb = np.ascontiguousarray(frame_rgb)

        # Convert to MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        # Detect hand
        timestamp_ms = frame_index * 33

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if result.hand_landmarks:

            hand_landmarks = result.hand_landmarks[0]

            # Draw landmarks
            draw_landmarks(frame, hand_landmarks)

            # Extract features
            features = extract_landmarks(hand_landmarks)

            # Predict character
            input_data = np.asarray(features).reshape(1, -1)

            prediction = model.predict(input_data)
            predicted_character = prediction[0]

            probabilities = model.predict_proba(input_data)
            confidence = np.max(probabilities) * 100

            # Display prediction
            cv2.putText(
                frame,
                f"Prediction: {predicted_character}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}%",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "No hand detected",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("Sign Language Recognition", frame)

        # Press Q to quit
        if cv2.waitKey(25) & 0xFF == ord("q"):
            break


# --------------------------------------------------
# 8. RELEASE RESOURCES
# --------------------------------------------------

cap.release()
cv2.destroyAllWindows()
