from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = {
        "Person ID": int(request.form["person_id"]),
        "Gender": request.form["gender"],
        "Age": int(request.form["age"]),
        "Occupation": request.form["occupation"].title(),
        "Sleep Duration": float(request.form["sleep_duration"]),
        "Physical Activity Level": int(request.form["physical_activity"]),
        "Stress Level": int(request.form["stress_level"]),
        "BMI Category": request.form["bmi_category"],
        "Heart Rate": int(request.form["heart_rate"]),
        "Daily Steps": int(request.form["daily_steps"]),
        "Sleep Disorder": request.form["sleep_disorder"]
    }

    input_df = pd.DataFrame([data])

    input_df["Gender"] = encoders["Gender"].transform(input_df["Gender"])
    input_df["Occupation"] = encoders["Occupation"].transform(input_df["Occupation"])
    input_df["BMI Category"] = encoders["BMI Category"].transform(input_df["BMI Category"])

    # Debug prints
    print("Input:", input_df["Sleep Disorder"].iloc[0])
    print("Encoder classes:", encoders["Sleep Disorder"].classes_)
    print("Occupation classes:", encoders["Occupation"].classes_)

    input_df["Sleep Disorder"] = encoders["Sleep Disorder"].transform(
        input_df["Sleep Disorder"]
    )

    prediction = model.predict(input_df)
    prediction = round(prediction[0], 2)

    if prediction >= 8:
        message = "Excellent Sleep Quality 😴✨"
    elif prediction >= 6:
        message = "Good Sleep Quality 😊"
    elif prediction >= 4:
        message = "Average Sleep Quality 🙂"
    else:
        message = "Poor Sleep Quality 😟"

    return render_template(
        "index.html",
        prediction_text=f"Predicted Sleep Quality: {prediction}",
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)