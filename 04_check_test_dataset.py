import pandas as pd

# Load test dataset
test_data = pd.read_csv("dataset/g_test.csv")

print("TEST DATA SHAPE")
print(test_data.shape)

# Check missing values
print("\nMISSING VALUES")
print(test_data.isnull().sum().sum())

# Separate pixels
pixels = test_data.drop("label", axis=1)

# Check pixel range
print("\nPIXEL VALUE RANGE")
print("Minimum:", pixels.min().min())
print("Maximum:", pixels.max().max())

# Check labels
print("\nNUMBER OF UNIQUE LABELS")
print(test_data["label"].nunique())

print("\nUNIQUE LABELS")
print(sorted(test_data["label"].unique()))

# Check class distribution
print("\nCLASS DISTRIBUTION")
print(test_data["label"].value_counts().sort_index())