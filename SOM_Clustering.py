import numpy as np
import matplotlib.pyplot as plt
from minisom import MiniSom

# Create three groups of data
np.random.seed(42)

group1 = np.random.normal(
    loc=[2, 2], scale=0.5, size=(50, 2)
)

group2 = np.random.normal(
    loc=[7, 7], scale=0.5, size=(50, 2)
)

group3 = np.random.normal(
    loc=[2, 7], scale=0.5, size=(50, 2)
)

# Combine the groups
data = np.vstack((group1, group2, group3))

# Normalize data
minimum = data.min(axis=0)
maximum = data.max(axis=0)
data = (data - minimum) / (maximum - minimum)

# Create SOM
som = MiniSom(
    x=10,
    y=10,
    input_len=2,
    sigma=1.5,
    learning_rate=0.5,
    random_seed=42
)

# Train SOM
som.random_weights_init(data)
som.train_random(data, 2000)

# Display SOM heatmap
plt.figure(figsize=(8, 6))
plt.imshow(som.distance_map(), cmap="coolwarm")
plt.colorbar(label="Neuron Distance")

# Show three groups using different colors
colors = ["red", "green", "blue"]

for i, sample in enumerate(data):
    x, y = som.winner(sample)
    group = i // 50

    plt.plot(
        y, x,
        "o",
        markerfacecolor="none",
        markeredgecolor=colors[group],
        markersize=6
    )

plt.title("SOM Clustering - Three Groups")
plt.xlabel("Column")
plt.ylabel("Row")

plt.savefig("SOM_Clustering_Result.png", dpi=300, bbox_inches="tight")
plt.show(block=True)
