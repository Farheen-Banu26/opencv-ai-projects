import cv2
import os

# -----------------------------
# Check video file
# -----------------------------
video_path = "traffic.mp4"
print(os.path.exists(video_path))

if not os.path.exists(video_path):
    print("Video file not found")
    exit()

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Video not opened")
    exit()

# -----------------------------
# Background Subtractor
# -----------------------------
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=60,
    detectShadows=False
)

while True:
    ret, frame = cap.read()

    # End of video
    if not ret:
        print("Video completed")
        break

    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Freeze background learning for traffic
    fg_mask = bg_subtractor.apply(blur, learningRate=0)

    # Thresholding & noise removal
    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=3)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    object_count = 0

    # -----------------------------
    # Vehicle filtering
    # -----------------------------
    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Remove very small & very large blobs
        if area < 1200 or area > 20000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # Remove road patches / long shadows
        if w > 2.5 * h or h < 20:
            continue

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        object_count += 1

    # -----------------------------
    # Display alert
    # -----------------------------
    if object_count > 0:
        cv2.putText(
            frame,
            f"ALERT! Objects: {object_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )
    else:
        cv2.putText(
            frame,
            "No Movement",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Video Surveillance Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(40) == 27:
        break

cap.release()
cv2.destroyAllWindows()
