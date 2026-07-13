import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score
)

# ======================================================
# Create Output Folder
# ======================================================

os.makedirs("output", exist_ok=True)

# ======================================================
# Load Dataset
# ======================================================

df = pd.read_csv("dataset/churn-bigml-80.csv")

print("\nFirst Five Rows\n")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values\n")
print(df.isnull().sum())

# ======================================================
# Remove Unnecessary Columns
# ======================================================

columns_to_drop = ["State", "Area code", "Phone"]

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# ======================================================
# Encode Yes/No and Target Columns
# ======================================================

# Convert Yes/No to 1/0
df["International plan"] = df["International plan"].map({"Yes": 1, "No": 0})
df["Voice mail plan"] = df["Voice mail plan"].map({"Yes": 1, "No": 0})

# Convert True/False to 1/0
df["Churn"] = df["Churn"].map({True: 1, False: 0, "True": 1, "False": 0})

target_column = "Churn"

X = df.drop(columns=[target_column])
y = df[target_column]


# ======================================================
# Features and Target
# ======================================================

target_column = "Churn"

X = df.drop(target_column, axis=1)

y = df[target_column]

print(df.dtypes)

# ======================================================
# Train Test Split
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ======================================================
# Feature Scaling
# ======================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ======================================================
# Logistic Regression Model
# ======================================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ======================================================
# Prediction
# ======================================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

# ======================================================
# Evaluation Metrics
# ======================================================

accuracy = accuracy_score(y_test,y_pred)

precision = precision_score(y_test,y_pred)

recall = recall_score(y_test,y_pred)

f1 = f1_score(y_test,y_pred)

auc = roc_auc_score(y_test,y_prob)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")

print(f"AUC Score : {auc:.4f}")

print("\nClassification Report\n")

print(classification_report(y_test,y_pred))

# ======================================================
# Feature Importance
# ======================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

importance["Odds Ratio"] = np.exp(importance["Coefficient"])

importance = importance.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nFeature Importance\n")

print(importance)

importance.to_csv(
    "output/feature_importance.csv",
    index=False
)

# ======================================================
# Confusion Matrix
# ======================================================

cm = confusion_matrix(y_test,y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("output/confusion_matrix.png")

plt.show()

# ======================================================
# ROC Curve
# ======================================================

fpr,tpr,_ = roc_curve(y_test,y_prob)

plt.figure(figsize=(7,5))

plt.plot(fpr,tpr,label=f"AUC = {auc:.3f}")

plt.plot([0,1],[0,1],"k--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("output/roc_curve.png")

plt.show()

print("\nProject Completed Successfully!")