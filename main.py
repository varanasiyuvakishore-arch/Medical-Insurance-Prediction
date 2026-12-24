import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
df = pd.read_csv("insurance.csv")

print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())
print(df.describe())

# Data Preprocessing

print("Missing Values:")
print(df.isnull().sum())

print("Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)
# Categorical Data Encoding
df['sex'] = df['sex'].map({'male': 1, 'female': 0})

df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})

df['region'] = df['region'].map({
    'southwest': 0,
    'southeast': 1,
    'northwest': 2,
    'northeast': 3
})

print(df.head())

# Feature Selection

X = df.drop('charges', axis=1)
y = df['charges']

print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split
# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LinearRegression
# Model Training

model = LinearRegression()

model.fit(X_train, y_train)
# Model Prediction

y_pred = model.predict(X_test)

print(y_pred[:5])
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Model Evaluation

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Actual vs Predicted

comparison = pd.DataFrame({
    'Actual Charges': y_test.values,
    'Predicted Charges': y_pred
})

print(comparison.head(10))

# Actual vs Predicted Graph

# Actual vs Predicted Graph

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Insurance Charges")

plt.tight_layout()

plt.savefig("outputs/actual_vs_predicted.png", dpi=300)

plt.show()
# New Prediction

# New Prediction

new_data = pd.DataFrame({
    'age': [30],
    'bmi': [25.5],
    'children': [1],
    'sex': [1],
    'smoker': [0],
    'region': [2]
})

new_data = new_data[X.columns]

prediction = model.predict(new_data)

print("Predicted Insurance Charges:", prediction[0])

# Model Saving

with open("insurance_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")
# Model Loading

with open("insurance_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

print("Model Loaded Successfully!")

#project results
### Model Performance

![Model Results](outputs/medical_insurance_project_results.png)

### Actual vs Predicted Graph

![Actual vs Predicted](outputs/actual_vs_predicted.png)
