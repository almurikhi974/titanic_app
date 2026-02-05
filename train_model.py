"""Train a Random Forest classifier on the Titanic dataset and save the model."""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# ── Build the dataset inline (subset of Kaggle Titanic) ─────────────────────
# Columns: Survived, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
RAW_DATA = """Survived,Pclass,Sex,Age,SibSp,Parch,Fare,Embarked
0,3,male,22,1,0,7.25,S
1,1,female,38,1,0,71.28,C
1,3,female,26,0,0,7.925,S
1,1,female,35,1,0,53.1,S
0,3,male,35,0,0,8.05,S
0,3,male,,0,0,8.4583,Q
0,1,male,54,0,0,51.8625,S
0,3,male,2,3,1,21.075,S
1,3,female,27,0,2,11.1333,S
1,2,female,14,1,0,30.0708,C
1,3,female,4,1,1,16.7,S
1,1,female,58,0,0,26.55,S
0,3,male,20,0,0,8.05,S
0,3,male,39,1,5,31.275,S
0,3,female,14,0,0,7.8542,S
1,2,female,55,0,0,16.0,S
0,3,male,2,4,1,29.125,Q
1,2,male,,0,0,13.0,S
0,3,female,31,1,0,18.0,S
1,3,female,,0,0,7.225,C
0,2,male,35,0,0,26.0,S
1,2,male,34,0,0,13.0,S
1,3,female,15,0,0,8.0292,Q
1,1,male,28,0,0,35.5,S
0,3,female,8,3,1,21.075,S
1,3,female,38,1,5,31.3875,S
0,3,male,,0,0,7.225,C
1,1,male,19,3,2,263.0,S
1,3,female,,1,0,7.75,Q
0,3,male,,0,0,7.8958,S
0,1,male,40,0,0,27.7208,C
1,1,female,,1,0,146.5208,C
0,3,male,,0,0,7.75,Q
1,2,male,66,0,0,10.5,S
0,1,male,28,1,0,82.1708,C
0,1,male,42,1,0,52.0,S
1,3,male,,0,0,7.2292,C
0,3,male,21,0,0,8.05,S
0,3,female,18,2,0,18.0,S
1,3,female,14,1,0,11.2417,C
0,3,female,24,0,0,7.8958,S
0,2,female,26,0,0,13.0,S
0,2,male,25,0,0,13.0,S
1,2,female,24,0,2,27.0,S
0,3,male,32,0,0,7.8958,S
0,3,male,,0,0,7.8958,S
0,3,male,40,1,0,15.85,S
1,3,female,19,1,0,7.8542,S
0,3,male,18,0,0,6.75,Q
1,1,female,63,1,0,77.9583,S
1,3,female,,0,0,7.75,Q
0,3,male,,8,2,69.55,S
1,2,female,23,0,0,10.5,S
1,1,female,49,1,0,89.1042,C
0,3,male,32,0,0,7.925,S
0,3,male,28,0,0,7.775,S
1,1,male,,0,0,30.5,S
0,3,male,17,0,0,8.05,S
1,3,female,33,3,0,15.85,S
0,3,male,16,1,3,34.375,S
0,1,male,,1,0,28.0,S
0,3,male,28,0,0,22.525,S
1,1,female,23,3,2,263.0,S
0,3,male,24,0,0,9.5,S
0,3,male,29,0,0,9.5,S
0,3,male,20,0,0,7.8958,S
1,1,female,46,1,0,61.175,S
0,3,male,26,1,2,20.575,S
0,3,male,59,0,0,7.25,S
0,3,male,,0,0,8.05,S
0,1,male,71,0,0,34.6542,C
0,3,male,23,0,0,7.8542,S
1,2,female,34,0,1,23.0,S
0,2,male,34,1,0,26.0,S
0,3,female,28,0,0,7.8958,S
0,1,male,,0,0,25.7417,C
0,3,male,21,0,0,73.5,S
0,3,male,33,0,0,7.775,S
0,3,male,37,2,0,7.925,S
0,3,male,28,0,0,10.5,S
1,1,female,21,0,1,151.55,S
1,3,male,,0,0,7.7958,S
1,1,female,38,0,0,0.0,S
0,3,male,,0,0,7.775,S
0,1,male,47,0,0,25.5875,S
0,3,female,,1,0,14.4542,C
0,3,male,,0,0,7.5,S
0,1,male,24,0,1,247.5208,C
1,2,female,22,1,1,26.0,S
1,3,female,27,0,0,7.925,S
0,3,male,36,0,0,7.4958,S
0,2,male,18,0,0,13.0,S
1,2,female,24,0,0,13.0,S
0,3,male,,0,0,8.05,S
0,3,male,45,0,0,8.05,S
0,1,male,,0,0,26.55,S
0,3,male,61,0,0,6.2375,S
0,3,male,4,4,1,39.6875,S
0,3,female,,0,0,8.05,S
0,3,male,21,0,0,7.8542,S
0,1,male,56,0,0,30.6958,C
0,3,male,18,1,1,20.2125,S
0,3,male,,3,1,7.25,S
1,1,female,50,0,1,28.7125,C
0,2,male,30,0,0,13.0,S
0,3,male,36,0,0,7.4958,S
0,3,female,,0,0,7.75,Q
0,2,male,,0,0,0.0,S
0,3,male,9,4,2,31.275,S
0,2,male,1,2,1,39.0,S
1,3,female,,0,0,7.75,Q
0,3,male,,2,0,21.6792,C
1,2,female,45,0,0,13.5,S
0,3,male,40,1,4,27.9,S
1,1,female,,0,0,27.7208,C
0,3,male,36,0,0,7.4958,S
1,2,female,32,0,0,13.0,S
0,3,male,19,0,0,7.8958,S
1,2,female,19,1,0,26.0,S
1,3,male,,0,0,7.225,C
0,1,male,28,0,0,30.5,S
1,3,female,,0,0,7.875,Q
0,3,male,17,0,0,8.6625,S
0,3,male,26,2,0,7.225,C
0,2,male,32,0,0,13.0,S
0,3,female,16,0,0,7.65,S
1,1,male,21,0,1,77.2875,S
0,3,male,26,0,0,7.8958,C
1,1,male,,0,0,0.0,S
0,2,male,32,0,0,10.5,S
0,3,male,25,0,0,7.05,S
0,3,male,,0,0,7.25,S
0,3,male,,0,0,8.05,S
1,1,female,33,1,0,53.1,S
0,3,male,39,0,0,24.15,S
0,2,male,27,0,0,10.5,S
0,3,male,18,0,0,7.7958,S
0,2,male,34,0,0,13.0,S
1,1,female,25,1,2,151.55,S
0,3,male,28,0,0,7.8958,S
0,2,female,27,0,0,21.0,S
0,2,male,45,0,0,13.5,S
1,1,female,42,0,0,26.2875,S
0,1,male,22,0,0,135.6333,C
1,2,female,24,0,0,13.0,S
0,1,male,,1,0,82.1708,C
0,3,male,48,0,0,7.75,Q
0,3,male,29,0,0,7.8958,S
0,3,male,43,0,0,8.05,S
0,3,male,64,0,0,7.75,Q
0,2,female,27,3,0,25.4667,S
0,3,male,,0,0,7.55,S
0,3,female,30,0,0,7.55,S
1,1,female,48,1,0,76.7292,C
1,2,female,27,0,0,13.5,S
1,3,female,,1,0,14.4583,C
0,3,male,18,0,0,6.4958,S
0,3,male,34,0,0,8.05,S
1,1,female,15,0,1,211.3375,S
0,1,male,28,0,0,26.55,S
0,3,male,46,0,0,7.75,S
1,1,female,64,0,2,83.1583,C
0,2,male,19,0,0,10.5,S
1,3,male,,0,0,7.8958,S
1,1,female,18,1,0,108.9,C
0,3,male,,0,0,7.7958,S
0,3,male,24,0,0,7.7958,S
0,3,female,,0,0,7.7500,Q
0,3,female,16,0,0,7.7333,Q
1,3,female,22,0,0,7.775,S
1,1,female,24,0,0,69.3,C
0,3,male,19,0,0,8.1583,S
1,1,female,18,0,2,79.65,S
0,3,male,,0,0,7.8958,S
0,3,male,48,0,0,7.8542,S
0,1,male,,0,0,26.55,S
1,1,female,22,0,0,135.6333,C
0,3,male,22,0,0,7.25,S
1,1,male,31,0,0,50.4958,S
1,3,female,30,1,1,16.1,S
1,2,female,18,0,0,12.35,Q
0,3,male,22,0,0,7.8958,S
0,3,male,,0,0,69.55,S
1,2,male,,0,0,13.0,S
1,2,female,34,1,1,32.5,S
0,2,male,29,1,0,26.0,S
0,3,male,28,0,0,7.8958,S
0,3,male,51,0,0,8.05,S
0,2,male,32,0,0,13.0,S
1,1,female,14,1,2,120.0,S
0,2,male,19,1,0,36.75,S
0,3,male,,0,0,7.8958,C
0,3,male,,0,0,7.8958,S
0,1,male,39,0,0,0.0,S
0,3,female,33,1,1,20.525,S
1,2,female,26,0,0,10.5,S
0,3,male,39,0,0,7.05,S
0,3,male,35,0,0,7.8958,C
0,3,female,6,4,2,31.275,S
0,3,male,30,0,0,8.05,S
1,1,female,,,25.7417,C
0,3,male,,0,0,9.8458,S
0,3,male,23,0,0,7.8958,S
0,2,male,31,1,1,37.0042,C
0,3,male,43,0,0,6.45,S
0,3,male,10,3,0,27.9,S
1,1,female,52,1,1,93.5,S
1,3,male,,0,0,8.4042,S
0,3,male,27,0,0,7.7958,S
0,3,male,38,0,0,7.05,S
1,3,female,27,0,1,12.475,S
0,1,male,,0,0,25.7417,C
1,2,male,2,0,1,10.5,S
0,3,male,,0,0,7.55,S
0,3,male,,0,0,7.55,S
1,2,female,1,0,2,12.2875,S
0,3,male,,0,0,8.05,S
1,1,female,62,0,0,80.0,
0,3,female,15,1,0,14.4542,C
0,2,male,0.83,1,1,18.75,S
1,3,female,,0,0,7.2292,C
1,2,female,23,0,0,13.7917,C
0,3,male,18,0,0,7.8542,S
1,1,female,39,1,1,83.1583,C
0,3,male,21,0,0,8.6625,S
0,3,male,,0,0,8.05,S
1,1,female,18,0,1,108.9,C
0,3,male,20,0,0,7.8542,S
0,3,male,,0,0,8.3625,S
0,1,male,30,0,0,27.7208,C
1,1,female,36,0,0,262.375,C
0,3,female,25,1,2,18.7875,C
1,1,male,24,0,0,26.2833,S
0,3,male,40,0,0,7.225,C
0,3,female,3,1,1,13.775,S
0,3,male,42,0,0,8.4042,S
0,3,male,23,0,0,7.8292,Q
0,1,male,,0,0,26.55,S
0,3,male,15,0,0,8.05,S
0,3,male,25,1,0,7.775,S
0,3,male,,0,0,0.0,S
0,3,male,28,0,0,7.225,C
1,1,female,22,0,1,55.0,S
0,2,female,38,0,0,13.0,S
0,3,female,,0,0,7.75,Q
1,1,female,,0,0,27.7208,C
0,3,male,,,7.225,C
1,3,male,40,1,0,15.7417,C
0,3,male,29,1,0,7.0458,S
0,3,male,45,0,0,7.75,S
0,3,male,35,0,0,6.975,S
0,3,male,,1,0,7.775,S
0,3,male,30,0,0,7.75,Q
1,1,female,60,1,0,75.25,C
0,3,female,,0,0,6.4958,S
0,3,female,,0,0,7.75,Q
1,1,female,24,0,0,86.5,S
1,1,male,25,1,0,91.0792,C
0,3,male,18,1,0,7.775,S
0,3,male,19,0,0,7.775,S
0,1,male,22,0,0,29.7,C
0,3,female,,2,0,12.2875,S
1,3,female,28,0,0,7.7333,Q
1,2,female,25,0,1,13.0,S
1,3,female,,0,0,7.75,Q
0,3,male,19,0,0,8.05,S
0,2,male,65,0,0,26.55,S
1,1,female,28,0,0,110.8833,C
0,1,male,23,1,0,82.1708,C
0,3,male,45,0,0,7.75,S
1,3,female,7,0,2,12.2875,S
1,1,female,1,0,2,120.0,S
0,3,male,28,0,0,7.775,S
1,1,female,15,0,1,211.3375,S
0,3,male,33,0,0,7.775,S
0,3,male,,0,0,14.4,S
1,3,female,28,1,0,7.7292,Q
1,1,female,17,0,0,108.9,C
0,3,male,49,0,0,0.0,S
0,3,male,36,1,0,24.15,Q
1,1,female,46,0,0,26.55,S
0,3,male,,0,0,0.0,S
0,2,male,27,1,0,14.0,S
1,3,male,20,0,0,7.8542,S
1,2,male,14,0,0,11.5,S
0,2,male,60,1,1,39.0,S
0,2,male,25,1,0,26.0,S
0,3,male,14,0,0,7.8958,S
0,3,male,19,0,0,8.05,S
0,3,male,18,0,0,7.8958,S
0,1,female,15,0,1,211.3375,S
1,1,male,31,1,0,57.0,S
1,3,female,4,0,1,13.4167,C
0,3,male,,0,0,56.4958,S
1,1,male,25,0,0,26.55,S
0,1,male,60,0,0,26.55,S
0,3,male,52,0,0,7.8958,S
1,1,female,44,0,1,83.1583,C
1,3,female,,0,0,7.7292,Q
0,3,male,49,1,1,15.85,S
0,1,male,42,0,0,26.55,S
1,1,female,18,1,0,227.525,C
1,1,female,35,0,0,135.6333,C
0,3,male,18,0,0,6.4958,S
0,3,female,25,0,0,7.225,C
0,3,male,26,0,0,7.8958,S
0,2,male,39,0,0,13.0,S
1,2,female,45,0,0,13.0,S
"""

def prepare_data():
    """Load and preprocess the Titanic dataset."""
    from io import StringIO
    df = pd.read_csv(StringIO(RAW_DATA))

    # Convert numeric columns explicitly
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")

    # Fill missing Age with median
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Fill missing Embarked with mode
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Fill missing Fare with median
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # Encode Sex: male=0, female=1
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # Encode Embarked: S=0, C=1, Q=2
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = df[features]
    y = df["Survived"]
    return X, y, features


def train():
    """Train the model and save it."""
    X, y, features = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Did not survive", "Survived"])

    print(f"Model Accuracy: {accuracy:.2%}")
    print(f"\nClassification Report:\n{report}")

    model_path = os.path.join(os.path.dirname(__file__), "titanic_model.pkl")
    joblib.dump({"model": model, "features": features}, model_path)
    print(f"Model saved to {model_path}")
    return model


if __name__ == "__main__":
    train()
