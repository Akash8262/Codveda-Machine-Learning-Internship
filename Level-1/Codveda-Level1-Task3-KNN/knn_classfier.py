import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("dataset/iris.csv")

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
# Feature Scaling
# -----------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Find Best K
# -----------------------------

accuracy_scores = []

for k in range(1, 16):

    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy_scores.append(accuracy_score(y_test, prediction))

best_k = accuracy_scores.index(max(accuracy_scores)) + 1

print("\nBest K =", best_k)

# -----------------------------
# Train Final Model
# -----------------------------

knn = KNeighborsClassifier(n_neighbors=best_k)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

# -----------------------------
# Metrics
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", accuracy)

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
# Accuracy vs K Graph
# -----------------------------

plt.figure(figsize=(8,5))

plt.plot(range(1,16), accuracy_scores, marker='o')

plt.xlabel("K Value")

plt.ylabel("Accuracy")

plt.title("Accuracy vs K")

plt.grid(True)

plt.savefig("output/accuracy_vs_k.png")

plt.show()

print("\nProject Completed Successfully")