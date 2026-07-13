import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# -----------------------------
# Create Output Folder
# -----------------------------

os.makedirs("output", exist_ok=True)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("dataset/iris.csv")

print("First Five Rows")
print(df.head())

# -----------------------------
# Features and Target
# -----------------------------

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Decision Tree Model
# -----------------------------

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

print("\nAccuracy :", accuracy)
print("F1 Score :", f1)

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig("output/confusion_matrix.png")

plt.show()

# -----------------------------
# Decision Tree Visualization
# -----------------------------

plt.figure(figsize=(14,8))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True
)

plt.title("Decision Tree")

plt.savefig("output/decision_tree.png")

plt.show()

# -----------------------------
# Feature Importance
# -----------------------------

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance")

print(importance)

plt.figure(figsize=(8,5))

importance.plot(kind="bar")

plt.title("Feature Importance")

plt.ylabel("Importance Score")

plt.tight_layout()

plt.savefig("output/feature_importance.png")

plt.show()

print("\nProject Completed Successfully!")