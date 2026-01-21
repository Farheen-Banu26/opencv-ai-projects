import cv2
import numpy as np
from fer import FER

# IP Webcam URL
IP_WEBCAM_URL = "http://192.0.0.4:8080/video"

# Initialize emotion detector
emotion_detector = FER(mtcnn=True)

cap = cv2.VideoCapture(IP_WEBCAM_URL)

if not cap.isOpened():
    print("❌ Could not connect to IP Webcam")
    exit()

print("📷 IP Webcam connected. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not received")
        break

    # Optional: mirror selfie
    frame = cv2.flip(frame, 1)

    try:
        # FER handles face detection internally
        results = emotion_detector.detect_emotions(frame)

        for result in results:
            (x, y, w, h) = result["box"]
            emotions = result["emotions"]

            # Get top emotion
            emotion = max(emotions, key=emotions.get)
            score = emotions[emotion]

            # Draw box & label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{emotion} ({score:.2f})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    except Exception as e:
        # Prevent crash on bad frames
        print("⚠️ Frame skipped:", e)

    cv2.imshow("Emotion Recognition (IP Webcam)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
