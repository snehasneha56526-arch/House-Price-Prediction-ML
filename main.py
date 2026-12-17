
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("cleaned_houses.csv")

# 1. Display first 5 rows
print("\nFIRST 5 ROWS:")
print(df.head())

# 2. Find the number of rows and columns
print("\nDATASET SHAPE:")
print(df.shape)

# 3. Display column names
print("\nCOLUMN NAMES:")
print(df.columns)

# 4. Check data types and missing values
print("\nDATASET INFORMATION:")
df.info()

# 5. Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())


# 6. Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 7. Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# 8. Remove duplicate records
df = df.drop_duplicates()

# 9. Check dataset after removing duplicates
print("\nDATASET AFTER REMOVING DUPLICATES:")
print(df.shape)


# 10. Detect outliers using IQR method

print("\nOUTLIER DETECTION:")

for column in df.columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print(f"\n{column}")
    print("Number of outliers:", len(outliers))

# 14. Feature selection

# Input features
X = df[[
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Age_years",
    "Distance_to_city_km"
]]

# Target variable
y = df["Price_lakhs"]

# Display input and target information
print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())

print("\nINPUT SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)


# 15. Split data into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Display dataset sizes
print("\nTRAINING AND TESTING DATA")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# 16. Train Linear Regression model

from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED!")

# Predict house prices using test data
y_pred = model.predict(X_test)

print("\nPREDICTED HOUSE PRICES:")
print(y_pred)

print("\nACTUAL HOUSE PRICES:")
print(y_test.values)

# 16. Train Linear Regression model

from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED!")

# Predict house prices using test data
y_pred = model.predict(X_test)

print("\nPREDICTED HOUSE PRICES:")
print(y_pred)

print("\nACTUAL HOUSE PRICES:")
print(y_test.values)

# 17. Evaluate the model

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# Display results
print("\nMODEL EVALUATION RESULTS")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 18. Interactive house price prediction

print("\n========== HOUSE PRICE PREDICTOR ==========")

area = float(input("Enter house area in sqft: "))

bedrooms = int(input("Enter number of bedrooms: "))

bathrooms = int(input("Enter number of bathrooms: "))

age = float(input("Enter house age in years: "))

distance = float(input("Enter distance from city in km: "))

# Create input data
new_house = pd.DataFrame([[
    area,
    bedrooms,
    bathrooms,
    age,
    distance
]], columns=X.columns)

# Predict house price
predicted_price = model.predict(new_house)

print("\n========== PREDICTION RESULT ==========")

print(f"Estimated House Price: Rs. {predicted_price[0]:.2f} Lakhs")

# 19. Save model evaluation results

import os

os.makedirs("results", exist_ok=True)

# Save evaluation metrics
with open("results/model_evaluation.txt", "w") as file:

    file.write("HOUSE PRICE PREDICTION - MODEL RESULTS\n")
    file.write("--------------------------------------\n")

    file.write(f"MAE: {mae:.4f} lakhs\n")
    file.write(f"MSE: {mse:.4f}\n")
    file.write(f"RMSE: {rmse:.4f} lakhs\n")
    file.write(f"R2 Score: {r2:.4f}\n")

# Save actual and predicted prices
comparison = pd.DataFrame({
    "Actual_Price": y_test.values,
    "Predicted_Price": y_pred
})

comparison.to_csv("results/prediction_comparison.csv", index=False)

print("\nEvaluation results saved successfully!")

#saving
import joblib

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/house_price_model.pkl")

print("\nTrained model saved successfully!")


