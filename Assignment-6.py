# ==========================================
# AI-ML Assignment 6
# Weather Condition Classification
# using Support Vector Machine (SVM)
# ==========================================

import requests
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ----------------------------------------
# Task 1 : Data Collection
# ----------------------------------------

url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    "latitude=28.6139"
    "&longitude=77.2090"
    "&start_date=2025-01-01"
    "&end_date=2025-12-31"
    "&hourly=temperature_2m,"
    "relative_humidity_2m,"
    "surface_pressure,"
    "wind_speed_10m"
)

response = requests.get(url)

weather = response.json()

df = pd.DataFrame({
    "Temperature": weather["hourly"]["temperature_2m"],
    "Humidity": weather["hourly"]["relative_humidity_2m"],
    "Pressure": weather["hourly"]["surface_pressure"],
    "WindSpeed": weather["hourly"]["wind_speed_10m"]
})

print("First Five Records\n")
print(df.head())

print("\nInput Features")
print(df.columns.tolist())

# Create Target Variable
df["Weather_Class"] = df["Temperature"].apply(
    lambda x: "Warm" if x >= 25 else "Cool"
)

print("\nTarget Variable")
print("Weather_Class")

# ----------------------------------------
# Task 2 : Data Preprocessing
# ----------------------------------------

print("\nMissing Values")
print(df.isnull().sum())

encoder = LabelEncoder()

df["Weather_Class"] = encoder.fit_transform(df["Weather_Class"])

X = df.drop("Weather_Class", axis=1)
y = df["Weather_Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------------------
# Task 3 : Model Development
# ----------------------------------------

model = SVC(kernel="rbf", random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ----------------------------------------
# Task 4 : Evaluation
# ----------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========== Model Evaluation ==========\n")

print(f"Accuracy Score : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1 Score       : {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()