import cv2
import matplotlib.pyplot as plt

# Step 1: Read the image
image = cv2.imread("person.jfif")

if image is None:
    raise FileNotFoundError("Please add person.jfif")

# Step 2: Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: Detect edges
edges = cv2.Canny(gray, 150, 250)

# Step 4: Display results
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")

plt.subplot(1, 3, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")

plt.subplot(1, 3, 3)
plt.imshow(edges, cmap="gray")
plt.title("Edge Detection")

plt.tight_layout()
plt.show()
