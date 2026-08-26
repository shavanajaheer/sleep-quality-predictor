import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
df = pd.read_csv("templates/dataset/cleaned_sleep_dataset.csv", keep_default_na=False)

df["Sleep Disorder"] = df["Sleep Disorder"].replace("", "None")
df = df.drop("Blood Pressure", axis=1)
encoders = {}
for col in ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le
X = df.drop("Quality of Sleep", axis=1)
y = df["Quality of Sleep"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, "model.pkl")
joblib.dump(encoders, "encoders.pkl")
print("Model trained successfully!")