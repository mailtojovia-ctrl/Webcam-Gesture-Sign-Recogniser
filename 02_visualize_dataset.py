import pandas as pd
import matplotlib.pyplot as plt

# Load the training dataset
train_data = pd.read_csv("dataset/g_train.csv")

# Create a figure containing 12 images
fig, axes = plt.subplots(3, 4, figsize=(10, 8))

for i, ax in enumerate(axes.flat):

    # Get the pixels of image i
    pixels = train_data.iloc[i, 1:].values

    # Get the label
    label = train_data.iloc[i, 0]

    # Convert 784 pixels into a 28 x 28 image
    image = pixels.reshape(28, 28)

    # Display image
    ax.imshow(image, cmap="gray")

    # Display label
    ax.set_title(f"Label: {label}")

    # Remove axis numbers
    ax.axis("off")

plt.tight_layout()
plt.show()