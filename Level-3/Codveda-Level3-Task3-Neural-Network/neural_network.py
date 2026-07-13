import os
import io
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ------------------------------------
# Create Output Folder
# ------------------------------------

os.makedirs("output", exist_ok=True)

# ------------------------------------
# Load Dataset
# ------------------------------------

df = pd.read_csv("dataset/iris.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# ------------------------------------
# Encode Target Labels
# ------------------------------------

encoder = LabelEncoder()
y = encoder.fit_transform(y)

# ------------------------------------
# Feature Scaling
# ------------------------------------

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ------------------------------------
# Train Test Split
# ------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------
# Neural Network
# ------------------------------------

from tensorflow.keras.layers import Dense, Input

model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')
])


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ------------------------------------
# Save Model Summary
# ------------------------------------

buffer = io.StringIO()
model.summary(print_fn=lambda x: buffer.write(x + "\n"))

with open("output/model_summary.txt", "w", encoding="utf-8") as f:
    f.write(buffer.getvalue())
# ------------------------------------
# Train Model
# ------------------------------------

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=8,
    verbose=1
)

# ------------------------------------
# Evaluate Model
# ------------------------------------

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"\nTest Accuracy: {accuracy:.4f}")

# ------------------------------------
# Predictions
# ------------------------------------

predictions = model.predict(X_test)
y_pred = predictions.argmax(axis=1)

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ------------------------------------
# Confusion Matrix
# ------------------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig("output/confusion_matrix.png")

plt.show()

# ------------------------------------
# Accuracy Curve
# ------------------------------------

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()

plt.savefig("output/accuracy_curve.png")

plt.show()

# ------------------------------------
# Loss Curve
# ------------------------------------

plt.figure(figsize=(8,5))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.savefig("output/loss_curve.png")

plt.show()

# ------------------------------------
# Save Model
# ------------------------------------

model.save("output/trained_model.keras")

print("\nProject Completed Successfully!")