import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# -----------------------------
# HSV ranges for multiple colors
# -----------------------------
color_ranges = {
    "Green": {
        "lower": np.array([40, 80, 80]),
        "upper": np.array([80, 255, 255]),
        "color": (0, 255, 0)
    },
    "Blue": {
        "lower": np.array([95, 80, 80]),
        "upper": np.array([130, 255, 255]),
        "color": (255, 0, 0)
    },
    "Red": {
        "lower": np.array([0, 120, 80]),
        "upper": np.array([10, 255, 255]),
        "color": (0, 0, 255)
    },
    "Yellow": {
        "lower": np.array([20, 100, 100]),
        "upper": np.array([35, 255, 255]),
        "color": (0, 255, 255)
    }
}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    for color_name, values in color_ranges.items():
        mask = cv2.inRange(hsv, values["lower"], values["upper"])

        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            if cv2.contourArea(cnt) > 1000:
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w // 2, y + h // 2

                cv2.rectangle(
                    frame, (x, y), (x+w, y+h), values["color"], 2
                )
                cv2.circle(frame, (cx, cy), 4, (0, 0, 0), -1)

                cv2.putText(
                    frame,
                    color_name,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    values["color"],
                    2
                )

    cv2.imshow("Multi-Color Object Tracking", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
