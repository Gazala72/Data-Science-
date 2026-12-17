import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load the dataset
# Our company has collected customer information.

df = pd.read_csv("Social_Network_Ads.csv")

print("First Five Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nPurchase Distribution:")
print(df["Purchased"].value_counts())


# Visualize customer purchasing behaviour

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Purchased")

plt.title("Customer Purchase Distribution")
plt.xlabel("Purchased (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()


# Prepare the dataset
# Remove User ID and convert Gender into numerical form.

df = df.drop("User ID", axis=1)

df = pd.get_dummies(df, columns=["Gender"], drop_first=True, dtype=int)

print("\nProcessed Dataset:")
print(df.head())


# Separate input and output variables

X = df.drop("Purchased", axis=1)
y = df["Purchased"]


# Split data into training and testing sets
# Both models will use the same training and testing records.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ==================================================
# PART A: LOGISTIC REGRESSION
# ==================================================

# Scale the input features
# Logistic Regression works better when features are scaled.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Create and train Logistic Regression model

log_model = LogisticRegression()

log_model.fit(X_train_scaled, y_train)


# Predict customer purchases

log_pred = log_model.predict(X_test_scaled)

print("\nLOGISTIC REGRESSION RESULTS")

print("Accuracy:", accuracy_score(y_test, log_pred))
print("Precision:", precision_score(y_test, log_pred))
print("Recall:", recall_score(y_test, log_pred))
print("F1 Score:", f1_score(y_test, log_pred))

print("\nClassification Report:")
print(classification_report(y_test, log_pred))


# Visualize Logistic Regression confusion matrix

plt.figure(figsize=(6, 5))

sns.heatmap(
    confusion_matrix(y_test, log_pred),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ==================================================
# PART B: DECISION TREE
# ==================================================

# Create and train Decision Tree model
# The tree learns rules from customer age, salary and gender.

tree_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)

tree_model.fit(X_train, y_train)


# Predict customer purchases

tree_pred = tree_model.predict(X_test)

print("\nDECISION TREE RESULTS")

print("Accuracy:", accuracy_score(y_test, tree_pred))
print("Precision:", precision_score(y_test, tree_pred))
print("Recall:", recall_score(y_test, tree_pred))
print("F1 Score:", f1_score(y_test, tree_pred))

print("\nClassification Report:")
print(classification_report(y_test, tree_pred))


# Visualize Decision Tree

plt.figure(figsize=(18, 9))

plot_tree(
    tree_model,
    feature_names=X.columns,
    class_names=["Not Purchased", "Purchased"],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree Classification")
plt.show()


# Display Decision Tree rules

rules = export_text(
    tree_model,
    feature_names=list(X.columns)
)

print("\nDECISION TREE RULES:")
print(rules)


# Visualize Decision Tree confusion matrix

plt.figure(figsize=(6, 5))

sns.heatmap(
    confusion_matrix(y_test, tree_pred),
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ==================================================
# PART C: MODEL COMPARISON
# ==================================================

# Compare both models

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [
        accuracy_score(y_test, log_pred),
        accuracy_score(y_test, tree_pred)
    ],
    "Precision": [
        precision_score(y_test, log_pred),
        precision_score(y_test, tree_pred)
    ],
    "Recall": [
        recall_score(y_test, log_pred),
        recall_score(y_test, tree_pred)
    ],
    "F1 Score": [
        f1_score(y_test, log_pred),
        f1_score(y_test, tree_pred)
    ]
})

print("\nFINAL MODEL COMPARISON:")
print(comparison)


# Visualize model performance

comparison.set_index("Model").plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Logistic Regression vs Decision Tree")
plt.ylabel("Performance Score")
plt.xlabel("Models")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.show()


# Final conclusion

print("\nFINAL CONCLUSION")

if accuracy_score(y_test, log_pred) > accuracy_score(y_test, tree_pred):
    print("Logistic Regression has better accuracy.")
elif accuracy_score(y_test, log_pred) < accuracy_score(y_test, tree_pred):
    print("Decision Tree has better accuracy.")
else:
    print("Both models have equal accuracy.")

print("Both models were trained using the same dataset.")
