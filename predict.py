
import pandas as pd
import joblib

# Load the saved machine learning model
model = joblib.load("model/house_price_model.pkl")

print("\n===== HOUSE PRICE PREDICTOR =====")

# Get house details from the user
area = float(input("Enter house area in sqft: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))
age = float(input("Enter house age in years: "))
distance = float(input("Enter distance from city in km: "))

# Prepare input data
new_house = pd.DataFrame([{
    "Area_sqft": area,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "Age_years": age,
    "Distance_to_city_km": distance
}])

# Predict house price
predicted_price = model.predict(new_house)[0]

print("\n===== PREDICTION RESULT =====")
print(f"Estimated House Price: Rs. {predicted_price:.2f} Lakhs")
