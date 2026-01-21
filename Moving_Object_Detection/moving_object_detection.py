import cv2

cap = cv2.VideoCapture(0)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=200, varThreshold=50, detectShadows=False
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for stability
    frame = cv2.resize(frame, (640, 480))

    # Blur to remove noise
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)

    fg_mask = bg_subtractor.apply(blurred)

    # Remove noise
    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        if cv2.contourArea(cnt) > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Moving Object Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
