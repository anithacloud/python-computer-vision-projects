import cv2

# Step 1: Open video
video = cv2.VideoCapture("walking.mp4")

if not video.isOpened():
    raise FileNotFoundError("walking.mp4 not found")

# Step 2: Read first frame
success, previous_frame = video.read()

if not success:
    video.release()
    raise ValueError("Cannot read video")

previous_gray = cv2.cvtColor(
    previous_frame, cv2.COLOR_BGR2GRAY
)

previous_gray = cv2.GaussianBlur(
    previous_gray, (5, 5), 0
)

# Step 3: Process video frames
while True:

    success, frame = video.read()

    if not success:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    # Step 4: Find differences
    difference = cv2.absdiff(
        previous_gray, gray
    )

    # Step 5: Threshold
    _, threshold = cv2.threshold(
        difference, 25, 255,
        cv2.THRESH_BINARY
    )

    threshold = cv2.dilate(
        threshold, None, iterations=4
    )

    # Step 6: Find contours
    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Step 7: Combine moving regions
    moving_contours = []

    for contour in contours:
        if cv2.contourArea(contour) >= 1000:
            moving_contours.append(contour)

    if moving_contours:
        all_points = cv2.vconcat(moving_contours)

        x, y, w, h = cv2.boundingRect(all_points)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Step 8: Resize video
    height, width = frame.shape[:2]

    new_width = 480
    new_height = int(height * new_width / width)

    resized_frame = cv2.resize(
        frame, (new_width, new_height)
    )

    # Step 9: Display video
    cv2.imshow("Motion Detection", resized_frame)

    previous_gray = gray.copy()

    # Press Q to stop
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

# Step 10: Close video
video.release()
cv2.destroyAllWindows()
