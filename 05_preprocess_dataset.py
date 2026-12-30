
import numpy as np
import pandas as pd
from pathlib import Path

# 1. Find the project and dataset folders
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

# 2. Load the CSV files
train_df = pd.read_csv(DATASET_DIR / "g_train.csv")
test_df = pd.read_csv(DATASET_DIR / "g_test.csv")

# 3. Separate labels from pixel values
X_train = train_df.drop(columns=["label"]).to_numpy()
y_train = train_df["label"].to_numpy()

X_test = test_df.drop(columns=["label"]).to_numpy()
y_test = test_df["label"].to_numpy()

# 4. Convert pixel values from 0–255 to 0–1
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# 5. Reshape each image into 28 x 28 pixels
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# 6. Print the results
print("PREPROCESSING COMPLETED")
print("-" * 40)

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)

print("Pixel range:", X_train.min(), "to", X_train.max())
print("Number of classes:", len(np.unique(y_train)))
print("Training labels:", np.unique(y_train))
print("Testing labels:", np.unique(y_test))
