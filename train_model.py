import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("house_price.csv")


# -----------------------------
# Select Features
# -----------------------------

X = df[
    [
        "bedrooms",
        "bathrooms",
        "sqft_living"
    ]
]


# Target

y = df["price"]



# -----------------------------
# Split Data
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# -----------------------------
# Train Model
# -----------------------------

model = LinearRegression()

model.fit(
    X_train,
    y_train
)



# -----------------------------
# Test Prediction
# -----------------------------

y_pred = model.predict(
    X_test
)



# -----------------------------
# Model Performance
# -----------------------------

r2 = r2_score(
    y_test,
    y_pred
)


mae = mean_absolute_error(
    y_test,
    y_pred
)


rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)



print("==============================")
print("📈 MODEL PERFORMANCE")
print("==============================")

print(
    "R² Score :",
    round(r2, 4)
)

print(
    "MAE :",
    round(mae, 2)
)

print(
    "RMSE :",
    round(rmse, 2)
)



# -----------------------------
# Save Model + Metrics
# -----------------------------

model_data = {

    "model": model,

    "r2_score": r2,

    "mae": mae,

    "rmse": rmse

}


joblib.dump(
    model_data,
    "model.pkl"
)


print("==============================")
print("✅ Model trained successfully")
print("✅ model.pkl updated")
print("==============================")