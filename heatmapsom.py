import numpy as np
import matplotlib.pyplot as plt
from minisom import MiniSom

# Step 1: Create sample data
data = np.random.rand(100, 2)

# Step 2: Create a SOM
som = MiniSom(
    x=5,
    y=5,
    input_len=2,
    sigma=1.0,
    learning_rate=0.5,
    random_seed=42
)

# Step 3: Initialize the weights
som.random_weights_init(data)

# Step 4: Train the SOM
som.train_random(data, 1000)
# Step 5: Visualize the SOM

plt.figure(figsize=(7, 6))

# Display the heatmap
plt.imshow(som.distance_map(), cmap="coolwarm")

# Plot training data points
for sample in data:
    x, y = som.winner(sample)

    plt.plot(
        y, x,
        "ko",
        markersize=5,
        markerfacecolor="none"
    )

# Add colorbar
plt.colorbar(label="Neuron Distance")

# Add title and labels
plt.title("SOM with Data Points")
plt.xlabel("Column")
plt.ylabel("Row")

# Display result
plt.show()
