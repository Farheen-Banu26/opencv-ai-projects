import cv2
from ultralytics import YOLO
import random

# Load YOLOv8 pre-trained model
model = YOLO("yolov8n.pt")  # lightweight & fast

# Video input
video_path = "traffic.mp4"
cap = cv2.VideoCapture(video_path)

# Vehicle classes in COCO dataset
vehicle_classes = ["car", "motorcycle", "bus", "truck"]

# Assign random colors to detections
colors = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))

    results = model(frame, conf=0.4, iou=0.5)

    object_count = 0

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]

            if cls_name in vehicle_classes:
                object_count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Assign color per object index
                if object_count not in colors:
                    colors[object_count] = (
                        random.randint(50, 255),
                        random.randint(50, 255),
                        random.randint(50, 255)
                    )

                color = colors[object_count]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    cls_name,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

    cv2.putText(
        frame,
        f"Vehicles Detected: {object_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    cv2.imshow("YOLO Vehicle Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
