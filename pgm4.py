import cv2
import numpy as np

# Step 1: Open video
video = cv2.VideoCapture("walking.mp4")

if not video.isOpened():
    raise FileNotFoundError("Video not found")

# Step 2: Create background subtractor
background = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=40,
    detectShadows=False
)

# Step 3: Create kernel for noise removal
kernel = np.ones((5, 5), np.uint8)

while True:

    success, frame = video.read()

    if not success:
        break

    # Step 4: Resize frame
    frame = cv2.resize(frame, (480, 360))

    # Step 5: Background subtraction
    mask = background.apply(frame, learningRate=0.001)

    # Step 6: Convert to binary
    _, binary = cv2.threshold(
        mask, 200, 255, cv2.THRESH_BINARY
    )

    # Step 7: Remove noise
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    # Step 8: Fill small gaps
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Step 9: Detect contours
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Keep the largest moving region
    if contours:
        largest = max(
            contours,
            key=cv2.contourArea
        )

        if cv2.contourArea(largest) > 1000:

            x, y, w, h = cv2.boundingRect(largest)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    # Step 10: Edge detection
    edges = cv2.Canny(binary, 50, 150)

    # Step 11: Display
    cv2.imshow("Motion Detection", frame)
    cv2.imshow("Binary Silhouette", binary)
    cv2.imshow("Edge Detection", edges)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
