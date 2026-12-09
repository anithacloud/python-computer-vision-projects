import cv2
import numpy as np
from pathlib import Path

# Step 1: Open video
video = cv2.VideoCapture("walking.mp4")

if not video.isOpened():
    raise FileNotFoundError("walking.mp4 not found")

# Create output folder
output = Path("output")
output.mkdir(exist_ok=True)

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

frame_number = 0

# Step 3: Process frames
while True:

    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    # Step 4: Motion detection
    difference = cv2.absdiff(
        previous_gray, gray
    )

    # Step 5: Binary motion mask
    _, binary = cv2.threshold(
        difference, 25, 255,
        cv2.THRESH_BINARY
    )

    # Step 6: Morphological operations
    kernel = np.ones((5, 5), np.uint8)

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    binary = cv2.dilate(
        binary, kernel, iterations=2
    )

    # Step 7: Detect contours
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    moving_contours = []

    for contour in contours:
        if cv2.contourArea(contour) >= 1000:
            moving_contours.append(contour)

    # Create a clean mask
    motion_mask = np.zeros_like(binary)

    if moving_contours:

        cv2.drawContours(
            motion_mask,
            moving_contours,
            -1,
            255,
            thickness=cv2.FILLED
        )

        all_points = np.concatenate(
            moving_contours, axis=0
        )

        x, y, w, h = cv2.boundingRect(
            all_points
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Step 8: Edge detection
    edges = cv2.Canny(
        motion_mask, 50, 150
    )

    # Step 9: Resize display images
    height, width = frame.shape[:2]

    new_width = 480
    new_height = int(
        height * new_width / width
    )

    size = (new_width, new_height)

    display_frame = cv2.resize(frame, size)
    display_mask = cv2.resize(motion_mask, size)
    display_edges = cv2.resize(edges, size)

    # Step 10: Show results
    cv2.imshow(
        "Original Motion Detection",
        display_frame
    )

    cv2.imshow(
        "Binary Motion Mask",
        display_mask
    )

    cv2.imshow(
        "Edge Detection",
        display_edges
    )

    # Step 11: Save every 10th frame
    if frame_number % 10 == 0:

        cv2.imwrite(
            str(output / f"binary_{frame_number}.png"),
            motion_mask
        )

        cv2.imwrite(
            str(output / f"edges_{frame_number}.png"),
            edges
        )

    previous_gray = gray.copy()

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

print("Processing completed")
print("Total frames:", frame_number)
