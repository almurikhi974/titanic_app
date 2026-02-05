"""Flask web application for Titanic survival prediction."""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "titanic_model.pkl")


def load_model():
    """Load the trained model. Train first if it doesn't exist."""
    if not os.path.exists(MODEL_PATH):
        from train_model import train
        train()
    data = joblib.load(MODEL_PATH)
    return data["model"], data["features"]


model, feature_names = load_model()


@app.route("/", methods=["GET"])
def index():
    """Render the input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle form submission and return prediction."""
    try:
        pclass = int(request.form["pclass"])
        sex = int(request.form["sex"])
        age = float(request.form["age"])
        sibsp = int(request.form["sibsp"])
        parch = int(request.form["parch"])
        fare = float(request.form["fare"])
        embarked = int(request.form["embarked"])

        input_df = pd.DataFrame(
            [[pclass, sex, age, sibsp, parch, fare, embarked]],
            columns=feature_names,
        )
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        result = {
            "survived": bool(prediction),
            "probability": f"{probability[1] * 100:.1f}",
            "input": {
                "pclass": pclass,
                "sex": "Female" if sex == 1 else "Male",
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": ["Southampton", "Cherbourg", "Queenstown"][embarked],
            },
        }
        return render_template("result.html", result=result)

    except (ValueError, KeyError) as e:
        return render_template("index.html", error=f"Invalid input: {e}")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
