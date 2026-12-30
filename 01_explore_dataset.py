import pandas as pd

# Load the training dataset
train_data = pd.read_csv("dataset/g_train.csv")

# Load the testing dataset
test_data = pd.read_csv("dataset/g_test.csv")

# Display basic information
print("TRAINING DATA")
print("Shape:", train_data.shape)

print("\nTESTING DATA")
print("Shape:", test_data.shape)

# Display the first 5 rows
print("\nFIRST 5 ROWS OF TRAINING DATA")
print(train_data.head())

# Display column names
print("\nCOLUMN NAMES")
print(train_data.columns.tolist())

# Display data types
print("\nDATA TYPES")
print(train_data.dtypes)

# Display number of classes
print("\nNUMBER OF UNIQUE LABELS")
print(train_data["label"].nunique())

# Display the labels
print("\nUNIQUE LABELS")
print(sorted(train_data["label"].unique()))