import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load cleaned dataset
df = pd.read_csv("cleaned_sleep_dataset.csv")

# Replace missing values in Sleep Disorder
df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")

# Create separate encoders for each categorical column
encoders = {}

categorical_columns = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Blood Pressure",
    "Sleep Disorder"
]

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Features and target
X = df.drop("Quality of Sleep", axis=1)
y = df["Quality of Sleep"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Save model and encoders
joblib.dump(model, "model.pkl")
joblib.dump(encoders, "encoders.pkl")

print("\n===== Model Training Completed Successfully =====")
print("model.pkl saved")
print("encoders.pkl saved")