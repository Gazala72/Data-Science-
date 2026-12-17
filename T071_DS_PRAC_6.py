# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the housing dataset
df = pd.read_csv("Housing.csv")

print("First Five Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

# Explore the relationship between area and price

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="area", y="price")
plt.title("House Area vs House Price")
plt.xlabel("Area (sq. ft.)")
plt.ylabel("Price")
plt.show()


# ==================================================
# PART A: SIMPLE LINEAR REGRESSION
# ==================================================

# Select one independent variable

X = df[["area"]]
y = df["price"]

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the Simple Linear Regression model

simple_model = LinearRegression()
simple_model.fit(X_train, y_train)

# Predict house prices

simple_pred = simple_model.predict(X_test)

# Display model coefficients

print("\nSIMPLE LINEAR REGRESSION")
print("Intercept:", simple_model.intercept_)
print("Coefficient:", simple_model.coef_[0])

# Evaluate the model

simple_mae = mean_absolute_error(y_test, simple_pred)
simple_rmse = np.sqrt(mean_squared_error(y_test, simple_pred))
simple_r2 = r2_score(y_test, simple_pred)

print("MAE:", simple_mae)
print("RMSE:", simple_rmse)
print("R2 Score:", simple_r2)

# Visualize the regression line

plt.figure(figsize=(8, 5))
plt.scatter(X_test["area"], y_test, label="Actual Prices")

plt.plot(
    X_test["area"],
    simple_pred,
    color="red",
    label="Regression Line"
)

plt.title("Simple Linear Regression")
plt.xlabel("Area (sq. ft.)")
plt.ylabel("House Price")
plt.legend()
plt.show()


# ==================================================
# PART B: MULTIPLE LINEAR REGRESSION
# ==================================================

# Add more predictors

features = ["area", "bedrooms", "bathrooms", "stories", "parking"]

X_multi = df[features]
y_multi = df["price"]

# Split using the same random state

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multi, y_multi, test_size=0.2, random_state=42
)

# Train the Multiple Linear Regression model

multi_model = LinearRegression()
multi_model.fit(X_train_m, y_train_m)

# Predict house prices

multi_pred = multi_model.predict(X_test_m)

# Display coefficients

print("\nMULTIPLE LINEAR REGRESSION")
print("Intercept:", multi_model.intercept_)

coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": multi_model.coef_
})

print(coefficients)

# Evaluate the multiple regression model

multi_mae = mean_absolute_error(y_test_m, multi_pred)
multi_rmse = np.sqrt(mean_squared_error(y_test_m, multi_pred))
multi_r2 = r2_score(y_test_m, multi_pred)

print("MAE:", multi_mae)
print("RMSE:", multi_rmse)
print("R2 Score:", multi_r2)

# Visualize actual vs predicted prices

plt.figure(figsize=(8, 5))
plt.scatter(y_test_m, multi_pred)

plt.plot(
    [y_test_m.min(), y_test_m.max()],
    [y_test_m.min(), y_test_m.max()],
    color="red"
)

plt.title("Multiple Regression: Actual vs Predicted")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.show()

# Visualize feature coefficients

plt.figure(figsize=(8, 5))
sns.barplot(data=coefficients, x="Feature", y="Coefficient")

plt.title("Impact of Additional Predictors")
plt.xlabel("House Features")
plt.ylabel("Regression Coefficient")
plt.show()


# ==================================================
# PART C: COMPARISON OF BOTH MODELS
# ==================================================

# Compare model performance

comparison = pd.DataFrame({
    "Model": ["Simple Linear Regression",
              "Multiple Linear Regression"],
    "MAE": [simple_mae, multi_mae],
    "RMSE": [simple_rmse, multi_rmse],
    "R2 Score": [simple_r2, multi_r2]
})

print("\nMODEL COMPARISON")
print(comparison)

# Visualize R2 score comparison

plt.figure(figsize=(8, 5))
sns.barplot(data=comparison, x="Model", y="R2 Score")

plt.title("Simple vs Multiple Regression")
plt.ylabel("R2 Score")
plt.xticks(rotation=10)
plt.show()

# Final conclusion

print("\nFINAL CONCLUSION")

if multi_r2 > simple_r2:
    print("Multiple Linear Regression performs better.")
else:
    print("Simple Linear Regression performs better.")

print("Both models use the same dataset and test records.")
