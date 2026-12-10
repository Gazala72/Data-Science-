import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

# Step 1: Load dataset
df = pd.read_csv("medical_cost_prediction_dataset.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

# Step 2: Separate input features and target
X = df.drop("annual_medical_cost", axis=1)
y = df["annual_medical_cost"]

# Step 3: Identify numerical and categorical columns
num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(exclude=np.number).columns

# Step 4: Preprocess numerical and categorical data

# Numerical data: Fill missing values and standardize
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical data: Fill missing values and encode
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numerical", num_pipeline, num_cols),
    ("categorical", cat_pipeline, cat_cols)
])

X_processed = preprocessor.fit_transform(X)

print("\nShape after preprocessing:", X_processed.shape)

# Step 5: Apply PCA
pca = PCA()
X_pca = pca.fit_transform(X_processed)

# Step 6: Calculate explained variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("\nExplained Variance Ratio:")
print(explained_variance)

print("\nCumulative Explained Variance:")
print(cumulative_variance)

# Step 7: Select components retaining 95% variance
n_components = np.argmax(cumulative_variance >= 0.95) + 1

print("\nNumber of Components Selected:", n_components)
print("Total Explained Variance:",
      round(cumulative_variance[n_components - 1] * 100, 2), "%")

# Reduce dataset using selected components
pca_95 = PCA(n_components=n_components)
X_reduced = pca_95.fit_transform(X_processed)

print("\nOriginal Processed Shape:", X_processed.shape)
print("Reduced Dataset Shape:", X_reduced.shape)

# Step 8: Plot explained variance
plt.figure(figsize=(8, 5))

plt.plot(range(1, len(cumulative_variance) + 1),
         cumulative_variance * 100,
         marker='o')

plt.axhline(y=95, color='red', linestyle='--',
            label='95% Variance')

plt.axvline(x=n_components, color='green',
            linestyle='--', label='Selected Components')

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("PCA - Explained Variance")
plt.legend()
plt.grid()
plt.show()

# Step 9: Visualize data in 2D reduced space
plt.figure(figsize=(8, 5))

scatter = plt.scatter(
    X_reduced[:, 0],
    X_reduced[:, 1],
    c=y,
    cmap='viridis',
    alpha=0.6
)

plt.colorbar(scatter, label="Annual Medical Cost")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - 2D Visualization of Medical Dataset")
plt.grid()
plt.show()
