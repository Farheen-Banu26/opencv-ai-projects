import cv2
import numpy as np
import os

# -----------------------------
# Dataset path
# -----------------------------
dataset_dir = "datasets"

faces = []
labels = []
label_map = {}
label_id = 0

# -----------------------------
# Read dataset
# -----------------------------
for person_name in os.listdir(dataset_dir):
    person_path = os.path.join(dataset_dir, person_name)

    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person_name

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        faces.append(img)
        labels.append(label_id)

    label_id += 1

# -----------------------------
# Convert to numpy arrays
# -----------------------------
faces = np.array(faces)
labels = np.array(labels)

# -----------------------------
# Train LBPH model
# -----------------------------
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)
model.save("face_model.yml")

print("Model trained successfully")
print("Labels:", label_map)
