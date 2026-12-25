
import pandas as pd
import numpy as np

# Preprocessing and ML imports
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# Evaluation metrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================
# 1. LOAD DATASET
# ==================================

df = pd.read_csv("hyderabad_house_prices_100_rows.csv")

print("\n========== DATASET INFO ==========")
print(df.head())
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())

# ==================================
# 2. DATA CLEANING
# ==================================

df = df.drop_duplicates()
df = df.dropna()

# ==================================
# 3. SEPARATE FEATURES AND TARGET
# ==================================

X = df.drop("price_inr", axis=1)
y = df["price_inr"]

# ==================================
# 4. DEFINE FEATURE TYPES
# ==================================

categorical_features = [
    "location",
    "furnishing"
]

numerical_features = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age_years",
    "floor_number",
    "total_floors",
    "parking_spaces"
]

# ==================================
# 5. TRAIN-TEST SPLIT
# ==================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==================================
# 6. PREPROCESSING
# ==================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# ==================================
# 7. CREATE ML PIPELINE
# ==================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# ==================================
# 8. TRAIN MODEL
# ==================================

model.fit(X_train, y_train)

print("\nModel trained successfully!")

# ==================================
# 9. MODEL EVALUATION
# ==================================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ==================================
# 10. ACTUAL VS PREDICTED
# ==================================

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\n========== PREDICTION RESULTS ==========")
print(results)

# ==================================
# 11. USER INPUT FOR NEW HOUSE
# ==================================

print("\n========== HOUSE PRICE PREDICTION ==========")

area = float(input("Enter area (sqft): "))
location = input("Enter location: ")
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
property_age_years = int(input("Enter property age (years): "))
floor_number = int(input("Enter floor number: "))
total_floors = int(input("Enter total floors: "))
parking_spaces = int(input("Enter parking spaces: "))
furnishing = input(
    "Enter furnishing (Furnished/Semi-furnished/Unfurnished): "
)

# Create DataFrame for unseen house
new_house = pd.DataFrame([{
    "area_sqft": area,
    "location": location,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "property_age_years": property_age_years,
    "floor_number": floor_number,
    "total_floors": total_floors,
    "parking_spaces": parking_spaces,
    "furnishing": furnishing
}])

# ==================================
# 12. PREDICT HOUSE PRICE
# ==================================

predicted_price = model.predict(new_house)

print("\n========== FINAL PREDICTION ==========")
print("Predicted House Price: ₹{:,.2f}".format(
    predicted_price[0]
))
