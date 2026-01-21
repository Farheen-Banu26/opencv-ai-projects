import cv2
from ultralytics import YOLO
import os

# -----------------------------
# Load YOLOv8 model
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# Video input
# -----------------------------
video_path = "traffic.mp4"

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

    # YOLO inference (higher confidence = more stable)
    results = model(frame, conf=0.7, iou=0.5)

    vehicle_count = 0

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            confidence = float(box.conf[0])

            # Filter only vehicle classes
            if cls_name not in vehicle_classes:
                continue

            # Optional: ignore very weak detections
            if confidence < 0.7:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = class_colors[cls_name]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{cls_name} {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            vehicle_count += 1

    cv2.putText(
        frame,
        f"Vehicles Detected: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    cv2.imshow("YOLO Vehicle Detection (Clean)", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
