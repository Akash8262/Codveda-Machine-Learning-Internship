import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# ---------------------------------
# Create Output Folder
# ---------------------------------

os.makedirs("output", exist_ok=True)

# ---------------------------------
# Load Dataset
# ---------------------------------

df = pd.read_csv("dataset/iris.csv")

print("First Five Rows")
print(df.head())

# ---------------------------------
# Features and Target
# ---------------------------------

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# ---------------------------------
# Train Test Split
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------------
# Hyperparameter Tuning
# ---------------------------------

param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [3, 5, None]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)
# ---------------------------------
# Save Grid Search Results
# ---------------------------------

results = pd.DataFrame(grid.cv_results_)

results.to_csv(
    "output/grid_search_results.csv",
    index=False
)

print("\nGrid Search Results saved successfully.")

print("\nBest Parameters")
print(grid.best_params_)

print(f"\nBest Cross Validation Accuracy : {grid.best_score_:.4f}")

model = grid.best_estimator_

# ---------------------------------
# Cross Validation
# ---------------------------------

scores = cross_val_score(
    model,
    X,
    y,
    cv=5
)

print("\nCross Validation Accuracy")

print(scores)

print("Average Accuracy :", scores.mean())

# ---------------------------------
# Prediction
# ---------------------------------

y_pred = model.predict(X_test)

# ---------------------------------
# Evaluation
# ---------------------------------

print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred, average="weighted"))
print("Recall :", recall_score(y_test, y_pred, average="weighted"))
print("F1 Score :", f1_score(y_test, y_pred, average="weighted"))

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ---------------------------------
# Confusion Matrix
# ---------------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig("output/confusion_matrix.png")

plt.show()

# ---------------------------------
# Feature Importance
# ---------------------------------

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

importance.to_csv(
    "output/feature_importance.csv",
    header=["Importance"]
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(8,5))

importance.plot(kind="bar")

plt.title("Random Forest Feature Importance")

plt.ylabel("Importance")

plt.tight_layout()

plt.savefig("output/feature_importance.png")

plt.show()

print("\nProject Completed Successfully!")


metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Value": [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred, average="weighted"),
        recall_score(y_test, y_pred, average="weighted"),
        f1_score(y_test, y_pred, average="weighted")
    ]
})

metrics.to_csv(
    "output/model_metrics.csv",
    index=False
)