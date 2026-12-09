# 1. Import required libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 2. Load the dataset
df = pd.read_csv("retail_store_sales.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# 3. Select numerical features
numerical_features = [
    "Price Per Unit",
    "Quantity",
    "Total Spent"
]

# 4. Handle missing numerical values using median
for col in numerical_features:
    df[col] = df[col].fillna(df[col].median())

# 5. Handle missing categorical values using mode
categorical_features = [
    "Category",
    "Item",
    "Payment Method",
    "Location",
    "Discount Applied"
]

for col in categorical_features:
    df[col] = df[col].fillna(df[col].mode()[0])

# 6. STANDARDIZATION
# StandardScaler converts values to mean 0 and standard deviation 1.

standard_scaler = StandardScaler()

standardized_data = standard_scaler.fit_transform(
    df[numerical_features]
)

standardized_df = pd.DataFrame(
    standardized_data,
    columns=numerical_features
)

print("\nStandardized Data:")
print(standardized_df.head())

# 7. NORMALIZATION
# MinMaxScaler converts values into the range 0 to 1.

minmax_scaler = MinMaxScaler()

normalized_data = minmax_scaler.fit_transform(
    df[numerical_features]
)

normalized_df = pd.DataFrame(
    normalized_data,
    columns=numerical_features
)

print("\nNormalized Data:")
print(normalized_df.head())

# 8. FEATURE DUMMIFICATION
# Convert categorical columns into numerical columns.

dummy_df = pd.get_dummies(
    df[categorical_features],
    drop_first=True,
    dtype=int
)

print("\nDummified Categorical Data:")
print(dummy_df.head())

print("\nShape After Dummification:")
print(dummy_df.shape)

# 9. Combine Standardized Features with Dummy Variables
standardized_final = pd.concat(
    [standardized_df, dummy_df],
    axis=1
)

print("\nFinal Dataset with Standardization and Dummification:")
print(standardized_final.head())

print("\nFinal Standardized Dataset Shape:")
print(standardized_final.shape)

# 10. Combine Normalized Features with Dummy Variables
normalized_final = pd.concat(
    [normalized_df, dummy_df],
    axis=1
)

print("\nFinal Dataset with Normalization and Dummification:")
print(normalized_final.head())

print("\nFinal Normalized Dataset Shape:")
print(normalized_final.shape)

# 11. Save the final datasets
standardized_final.to_csv("standardized_retail_data.csv", index=False)

normalized_final.to_csv("normalized_retail_data.csv", index=False)

print("\nBoth processed datasets saved successfully!")
