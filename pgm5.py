import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Step 1: Load segmentation model
model = YOLO("yolo11n-seg.pt")

# Step 2: Open video
video = cv2.VideoCapture("walking1.mp4")

if not video.isOpened():
    raise FileNotFoundError("walking.mp4 not found")

# Step 3: Create output folders
output = Path("output")
(output / "silhouettes").mkdir(
    parents=True, exist_ok=True
)
(output / "edges").mkdir(
    parents=True, exist_ok=True
)

frame_number = 0

# Step 4: Process video frames
while True:

    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    # Resize while keeping aspect ratio
    height, width = frame.shape[:2]
    new_width = 480
    new_height = int(height * new_width / width)

    frame = cv2.resize(
        frame, (new_width, new_height)
    )

    # Step 5: Detect and segment people
    results = model.predict(
        frame,
        classes=[0],
        conf=0.4,
        verbose=False
    )

    # Step 6: Create black binary image
    binary = np.zeros(
        frame.shape[:2],
        dtype=np.uint8
    )

    result = results[0]

    if (result.masks is not None
            and len(result.boxes) > 0):

        # Select person with highest confidence
        confidences = result.boxes.conf.cpu().numpy()
        index = int(np.argmax(confidences))

        # Extract person's segmentation mask
        mask = result.masks.data[index].cpu().numpy()

        # Resize mask to original frame size
        mask = cv2.resize(
            mask,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        # Convert mask to binary
        binary = np.where(
            mask > 0.5, 255, 0
        ).astype(np.uint8)

        # Step 7: Clean small gaps
        kernel = np.ones((3, 3), np.uint8)

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        # Step 8: Draw bounding box
        x1, y1, x2, y2 = (
            result.boxes.xyxy[index]
            .cpu().numpy().astype(int)
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # Step 9: Edge detection
    edges = cv2.Canny(
        binary, 50, 150
    )

    # Step 10: Display results
    cv2.imshow(
        "Person Detection", frame
    )

    cv2.imshow(
        "Binary Human Silhouette", binary
    )

    cv2.imshow(
        "Human Edge Detection", edges
    )

    # Step 11: Save every 10th frame
    if frame_number % 10 == 0:

        cv2.imwrite(
            str(
                output / "silhouettes" /
                f"frame_{frame_number:05d}.png"
            ),
            binary
        )

        cv2.imwrite(
            str(
                output / "edges" /
                f"frame_{frame_number:05d}.png"
            ),
            edges
        )

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

print("Person segmentation completed!")
print("Total frames:", frame_number)
