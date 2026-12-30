
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

# Find and load the trained CNN model
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "sign_language_cnn.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# Dataset labels and their corresponding letters
LABEL_TO_LETTER = {
    **{i: chr(ord("A") + i) for i in range(9)},
    **{i: chr(ord("A") + i) for i in range(10, 25)}
}

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    raise SystemExit

print("Live sign recognition started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not read camera frame.")
        break

    # Mirror the camera image for easier positioning
    frame = cv2.flip(frame, 1)

    # Define a square region for your hand
    x1, y1 = 150, 80
    x2, y2 = 450, 380

    roi = frame[y1:y2, x1:x2]

    # Convert the region to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Increase contrast between the hand and background
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, processed = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Make the image background dark when necessary
    if np.mean(processed) > 127:
        processed = cv2.bitwise_not(processed)

    # Resize to the CNN's expected input dimensions
    image = cv2.resize(processed, (28, 28))
    image = image.astype("float32") / 255.0
    image = image.reshape(1, 28, 28, 1)

    # Predict the sign
    probabilities = model.predict(image, verbose=0)
    predicted_label = int(np.argmax(probabilities[0]))
    confidence = float(probabilities[0][predicted_label])

    letter = LABEL_TO_LETTER.get(
        predicted_label, "Unknown"
    )

    # Display the prediction
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"Prediction: {letter}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

    cv2.putText(
        frame,
        f"Model score: {confidence:.1%}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 0), 2
    )

    cv2.imshow("Live Sign Recognition", frame)
    cv2.imshow("Processed Hand Region", processed)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
