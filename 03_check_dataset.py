import pandas as pd

# Load the training dataset
train_data = pd.read_csv("dataset/g_train.csv")

# Separate labels and pixels
labels = train_data["label"]
pixels = train_data.drop("label", axis=1)

# 1. Check for missing values
print("MISSING VALUES")
print(train_data.isnull().sum().sum())

# 2. Check pixel value range
print("\nPIXEL VALUE RANGE")
print("Minimum:", pixels.min().min())
print("Maximum:", pixels.max().max())

# 3. Check class distribution
print("\nCLASS DISTRIBUTION")
print(labels.value_counts().sort_index())