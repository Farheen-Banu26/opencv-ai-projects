import cv2
import os

# -----------------------------
# Configuration
# -----------------------------
haar_file = "haarcascade_frontalface_default.xml"
dataset_dir = "datasets"
person_name = "User1"   # CHANGE NAME FOR EACH PERSON
total_images = 50

# -----------------------------
# Load Haar Cascade
# -----------------------------
face_cascade = cv2.CascadeClassifier(haar_file)

if face_cascade.empty():
    print("ERROR: Haar Cascade file not loaded!")
    print("Check if haarcascade_frontalface_default.xml is correct")
    exit()
else:
    print("Haar Cascade loaded successfully")

# -----------------------------
# Create dataset folder
# -----------------------------
person_path = os.path.join(dataset_dir, person_name)
os.makedirs(person_path, exist_ok=True)

# -----------------------------
# Open Camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not opened")
    exit()

print("Collecting face images...")
print("Press ESC to stop early")

# -----------------------------
# Image size
# -----------------------------
face_width, face_height = 130, 100
count = 0

# -----------------------------
# Capture Loop
# -----------------------------
while count < total_images:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (face_width, face_height))

        count += 1
        file_path = os.path.join(person_path, f"{count}.png")
        cv2.imwrite(file_path, face)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Image {count}/{total_images}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("Dataset Creation", frame)

    if cv2.waitKey(10) == 27:  # ESC
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()

print(f"Dataset creation completed. {count} images saved.")
