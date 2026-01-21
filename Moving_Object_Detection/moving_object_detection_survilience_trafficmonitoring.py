import cv2

cap = cv2.VideoCapture(0)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=60,
    detectShadows=False
)

object_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    fg_mask = bg_subtractor.apply(blur)

    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=3)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    object_count = 0

    for cnt in contours:
        if cv2.contourArea(cnt) > 3500:  # Large objects only
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            object_count += 1

    # Surveillance alert text
    if object_count > 0:
        cv2.putText(
            frame,
            f"ALERT! Objects Detected: {object_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )
    else:
        cv2.putText(
            frame,
            "Area Clear",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Surveillance / Traffic Monitoring", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
