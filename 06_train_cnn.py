
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Make results more reproducible
np.random.seed(42)
tf.random.set_seed(42)

# Locate the dataset
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Load the CSV files
train_df = pd.read_csv(DATASET_DIR / "g_train.csv")
test_df = pd.read_csv(DATASET_DIR / "g_test.csv")

# Separate pixels and labels
X = train_df.drop(columns=["label"]).to_numpy(dtype="float32")
y = train_df["label"].to_numpy()

X_test = test_df.drop(columns=["label"]).to_numpy(dtype="float32")
y_test = test_df["label"].to_numpy()

# Normalize pixel values
X = X / 255.0
X_test = X_test / 255.0

# Reshape flattened pixels into grayscale images
X = X.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Create training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define the CNN architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, kernel_size=(3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Conv2D(
        64, kernel_size=(3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    # One output for each actual class label
    tf.keras.layers.Dense(25, activation="softmax")
])

# Configure training
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# Display the architecture
model.summary()

# Stop training if validation loss stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64,
    callbacks=[early_stopping]
)

# Evaluate on the separate test dataset
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=0
)

print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4%}")

# Generate predictions
probabilities = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(probabilities, axis=1)

# Report results for each actual class
class_labels = np.sort(np.unique(y_test))

print("\nClassification report:")
print(classification_report(
    y_test,
    predicted_labels,
    labels=class_labels,
    zero_division=0
))

# Save the trained model
model.save(PROJECT_DIR / "sign_language_cnn.keras")

# Plot training and validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(PROJECT_DIR / "training_accuracy.png")
plt.show()

# Plot the confusion matrix
cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=class_labels
)

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(range(len(class_labels)), class_labels)
plt.yticks(range(len(class_labels)), class_labels)
plt.colorbar()
plt.tight_layout()
plt.savefig(PROJECT_DIR / "confusion_matrix.png")
plt.show()

print("\nSaved model: sign_language_cnn.keras")
print("Saved plots: training_accuracy.png, confusion_matrix.png")
