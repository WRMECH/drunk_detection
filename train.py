import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("facial_drunk.keras")

# Load face detector
detector = MTCNN()

# Camera index for Mac
cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

# Check camera
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Camera started successfully")

while True:

    # Read frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Flip frame
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    faces = detector.detect_faces(rgb_frame)

    for face in faces:

        x, y, w, h = face['box']

        # Prevent negative coordinates
        x = max(0, x)
        y = max(0, y)

        # Crop face
        face_crop = frame[y:y+h, x:x+w]

        # Skip empty face
        if face_crop.size == 0:
            continue

        try:
            # Resize image
            face_crop = cv2.resize(face_crop, (128, 128))

            # Normalize image
            face_crop = face_crop.astype("float32") / 255.0

            # Reshape image
            face_crop = np.expand_dims(face_crop, axis=0)

            # Predict
            prediction = model.predict(face_crop, verbose=0)

            confidence = float(prediction[0][0])

            print("Prediction:", confidence)

            # Threshold
            if confidence > 0.35:
                label = "Drunk"
                color = (0, 0, 255)
            else:
                label = "Sober"
                color = (0, 255, 0)

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Display text
            text = f"{label} ({confidence:.2f})"

            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        except Exception as e:
            print("Prediction Error:", e)

    # Show output
    cv2.imshow("Video Drunk Detection", frame)

    # Quit with q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Closing program...")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()