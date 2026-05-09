import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("facial_drunk.keras")

# Labels
labels = ["Sober", "Drunk"]

# Load MTCNN face detector
detector = MTCNN()

# IMPORTANT:
# Use correct camera index for your Mac
cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Camera started successfully")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    faces = detector.detect_faces(rgb_frame)

    for face in faces:

        x, y, w, h = face['box']

        # Prevent negative values
        x = max(0, x)
        y = max(0, y)

        # Crop face
        face_crop = frame[y:y+h, x:x+w]

        try:
            # Resize face
            face_crop = cv2.resize(face_crop, (128, 128))

            # Normalize
            face_crop = face_crop.astype("float32") / 255.0

            # Reshape
            face_crop = np.expand_dims(face_crop, axis=0)

            # Predict
            prediction = model.predict(face_crop, verbose=0)

            # Binary prediction
            if prediction[0][0] > 0.5:
                label = labels[1]
                color = (0, 0, 255)  # Red
            else:
                label = labels[0]
                color = (0, 255, 0)  # Green

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Put text
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2
            )

        except Exception as e:
            print("Prediction Error:", e)

    # Show output
    cv2.imshow("Video Drunk Detection", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()