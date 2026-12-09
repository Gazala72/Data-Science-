# 1. Import libraries
import pandas as pd
import numpy as np

# 2. Read CSV file
df = pd.read_csv("retail_store_sales.csv")

print("Original Dataset:")
print(df.head())

# 3. Display shape of dataset
print("\nShape of Dataset:")
print(df.shape)

# 4. Display dataset information
print("\nDataset Information:")
df.info()

# 5. Display statistical description
print("\nStatistical Description:")
print(df.describe(include="all"))

# 6. Read and write JSON file
df.to_json("retail_store_sales.json", orient="records", indent=4)

json_df = pd.read_json("retail_store_sales.json")

print("\nData Read From JSON:")
print(json_df.head())

# 7. Selecting specific columns
print("\nSelected Columns:")
print(df[["Category", "Item", "Total Spent"]].head())

# 8. Filtering records
print("\nOnline Transactions:")
print(df[df["Location"] == "Online"].head())

print("\nTransactions Above 30 Price:")
print(df[df["Price Per Unit"] > 30].head())

print("\nTransactions Between 100 and 200:")
print(df[df["Total Spent"].between(100, 200)].head())

# 9. Replacing values
df["Payment Method"] = df["Payment Method"].replace(
    "Digital Wallet", "E-Wallet"
)

print("\nAfter Replacing Payment Method:")
print(df["Payment Method"].value_counts())

# Replacing multiple values
df["Location"] = df["Location"].replace({
    "Online": "Internet",
    "In-store": "Shop"
})

# 10. Renaming columns
df.rename(columns={
    "Customer ID": "Customer_Code",
    "Price Per Unit": "Unit_Price",
    "Total Spent": "Total_Amount",
    "Payment Method": "Payment_Type"
}, inplace=True)

print("\nRenamed Columns:")
print(df.columns)

# 11. Finding minimum, maximum, sum and mean
print("\nMinimum Values:")
print(df[["Unit_Price", "Quantity", "Total_Amount"]].min())

print("\nMaximum Values:")
print(df[["Unit_Price", "Quantity", "Total_Amount"]].max())

print("\nSum:")
print(df[["Unit_Price", "Quantity", "Total_Amount"]].sum())

print("\nMean:")
print(df[["Unit_Price", "Quantity", "Total_Amount"]].mean())

# 12. Finding unique values
print("\nUnique Categories:")
print(df["Category"].unique())

print("\nUnique Payment Types:")
print(df["Payment_Type"].unique())

# Frequency of values
print("\nCategory Counts:")
print(df["Category"].value_counts())

# 13. Checking missing values
print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# 14. Deleting rows with missing Item values
df_without_missing_rows = df.dropna(subset=["Item"])

print("\nShape After Deleting Rows:")
print(df_without_missing_rows.shape)

# 15. Deleting a column
df_without_column = df.drop(columns=["Discount Applied"])

print("\nShape After Deleting Column:")
print(df_without_column.shape)

# 16. Handling missing values (Imputation)
# Fill numerical columns with median
numeric_columns = ["Unit_Price", "Quantity", "Total_Amount"]

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical columns with mode
categorical_columns = ["Item", "Discount Applied"]

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Imputation:")
print(df.isnull().sum())

# 17. Removing outliers using IQR method
Q1 = df["Total_Amount"].quantile(0.25)
Q3 = df["Total_Amount"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nLower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

df_clean = df[
    (df["Total_Amount"] >= lower_limit) &
    (df["Total_Amount"] <= upper_limit)
]

print("\nShape After Removing Outliers:")
print(df_clean.shape)

# 18. Sorting data
print("\nSorting by Unit Price (Ascending):")
print(df_clean.sort_values(by="Unit_Price").head())

print("\nSorting by Total Amount (Descending):")
print(df_clean.sort_values(
    by="Total_Amount", ascending=False
).head())

# 19. Grouping data by Category
print("\nCategory-wise Total Sales:")
print(df_clean.groupby("Category")["Total_Amount"].sum())

# Category-wise count, sum and mean
print("\nCategory-wise Statistics:")
print(df_clean.groupby("Category")["Total_Amount"].agg(
    ["count", "sum", "mean"]
))

# 20. Grouping data by Payment Type
print("\nPayment Type-wise Total Sales:")
print(df_clean.groupby("Payment_Type")["Total_Amount"].sum())

# 21. Final cleaned dataset
print("\nFinal Cleaned Dataset:")
print(df_clean.head())

print("\nFinal Dataset Shape:")
print(df_clean.shape)
