import cv2
import numpy as np
import tensorflow as tf
from collections import deque
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("emotion_model.h5")

# Emotion labels
emotions = ['angry', 'disgust', 'fear', 'happy',
            'neutral', 'sad', 'surprise']

# Emotion colors (BGR)
emotion_colors = {
    "angry": (0, 0, 255),       # red
    "disgust": (0, 128, 0),
    "fear": (128, 0, 128),
    "happy": (0, 255, 0),       # green
    "neutral": (0, 255, 255),   # yellow
    "sad": (255, 0, 0),         # blue
    "surprise": (0, 165, 255)   # orange
}

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------- SMOOTHING MEMORY --------
history = deque(maxlen=10)
# ----------------------------------

# Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        # -------- SMART FACE CROP (PRO) --------
        pad = int(0.15 * w)

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)

        face = frame[y1:y2, x1:x2]
        # ----------------------------------------

        # -------- MODEL INPUT --------
        face = cv2.resize(face, (224, 224))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        face = np.array(face, dtype=np.float32)
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)
        # -----------------------------

        prediction = model.predict(face, verbose=0)[0]

        # -------- WEIGHTED SMOOTHING --------
        history.append(prediction)

        weights = np.linspace(1, 2, len(history))
        prediction_avg = np.average(
            history,
            axis=0,
            weights=weights
        )
        # ------------------------------------

        # -------- TOP-2 EMOTIONS --------
        top2 = prediction_avg.argsort()[-2:][::-1]

        emotion1 = emotions[top2[0]]
        emotion2 = emotions[top2[1]]

        conf1 = prediction_avg[top2[0]]
        conf2 = prediction_avg[top2[1]]
        # --------------------------------

        color = emotion_colors[emotion1]

        label = (
            f"{emotion1.upper()} {conf1*100:.1f}% | "
            f"{emotion2.upper()} {conf2*100:.1f}%"
        )

        # Draw face box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        cv2.rectangle(
            frame,
            (x1, y1 - 35),
            (x2, y1),
            color,
            -1
        )

        # Text
        cv2.putText(
            frame,
            label,
            (x1 + 5, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    cv2.imshow("Emotion Detector PRO", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()