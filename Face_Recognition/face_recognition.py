import cv2
import os

# -----------------------------
# Load Haar Cascade
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("ERROR: Haar cascade not loaded")
    exit()

# -----------------------------
# Load trained model
# -----------------------------
model = cv2.face.LBPHFaceRecognizer_create()
model.read("face_model.yml")

# -----------------------------
# Load label-name mapping
# -----------------------------
dataset_dir = "datasets"
names = {}
id = 0
for person_name in os.listdir(dataset_dir):
    names[id] = person_name
    id += 1

# -----------------------------
# Open camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not accessible")
    exit()

print("Face recognition started. Press ESC to exit.")

# -----------------------------
# Recognition loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (130, 100))

        label, confidence = model.predict(face)

        # Lower confidence = better match
        if confidence < 70:
            name = names[label]
            color = (0, 255, 0)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            f"{name} ({int(confidence)})",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
