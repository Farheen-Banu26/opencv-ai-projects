import cv2
import os

cascade_path = "haarcascade_frontalface_default.xml"

# Check file exists
if not os.path.exists(cascade_path):
    print("Cascade file NOT found")
    exit()

face_cascade = cv2.CascadeClassifier(cascade_path)

# Check file loaded
if face_cascade.empty():
    print("Failed to load Haar Cascade")
    exit()
else:
    print("Haar Cascade loaded successfully")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not accessible")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
