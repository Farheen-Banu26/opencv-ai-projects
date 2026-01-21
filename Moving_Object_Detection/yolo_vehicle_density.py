import cv2
import os
from ultralytics import YOLO

# -----------------------------
# Load YOLOv8 model
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# Video input
# -----------------------------
video_path = "traffic1.mp4"

if not os.path.exists(video_path):
    print("Video file not found")
    exit()

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error opening video")
    exit()

# -----------------------------
# Vehicle classes
# -----------------------------
vehicle_classes = ["car", "motorcycle", "bus", "truck"]

# Fixed colors per class
class_colors = {
    "motorcycle": (255, 0, 0),   # Blue
    "car": (0, 255, 0),          # Green
    "bus": (0, 255, 255),        # Yellow
    "truck": (0, 0, 255)         # Red
}

# -----------------------------
# Processing loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))

    # YOLO detection only (NO tracking)
    results = model(frame, conf=0.6, iou=0.5)

    vehicle_count = 0

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            confidence = float(box.conf[0])

            if cls_name not in vehicle_classes:
                continue

            if confidence < 0.6:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = class_colors[cls_name]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{cls_name}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            vehicle_count += 1

    # -----------------------------
    # Traffic Density Classification
    # -----------------------------
    if vehicle_count <= 10:
        density = "LOW"
        density_color = (0, 255, 0)
    elif vehicle_count <= 25:
        density = "MEDIUM"
        density_color = (0, 255, 255)
    else:
        density = "HIGH"
        density_color = (0, 0, 255)

    # -----------------------------
    # Display info
    # -----------------------------
    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    cv2.putText(
        frame,
        f"Traffic Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        density_color,
        3
    )

    cv2.imshow("YOLO Traffic Density (No Tracking)", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
