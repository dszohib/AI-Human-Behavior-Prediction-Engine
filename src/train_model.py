import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def train_behavior_model():
    if not os.path.exists("data/user_activity_logs.csv"):
        raise FileNotFoundError("❌ data/user_activity_logs.csv not found. Run generate_dataset.py first.")

    os.makedirs("models", exist_ok=True)

    df = pd.read_csv("data/user_activity_logs.csv")

    # Encode target action
    action_encoder = LabelEncoder()
    df["action_encoded"] = action_encoder.fit_transform(df["action"])

    # Encode categorical features
    platform_encoder = LabelEncoder()
    device_encoder = LabelEncoder()
    country_encoder = LabelEncoder()
    prev_action_encoder = LabelEncoder()

    df["platform_encoded"] = platform_encoder.fit_transform(df["platform"])
    df["device_encoded"] = device_encoder.fit_transform(df["device"])
    df["country_encoded"] = country_encoder.fit_transform(df["country"])
    df["previous_action_encoded"] = prev_action_encoder.fit_transform(df["previous_action"])

    # Feature selection
    features = [
        "platform_encoded",
        "device_encoded",
        "country_encoded",
        "session_length",
        "time_spent_seconds",
        "previous_action_encoded",
        "is_night",
        "churned"
    ]

    X = df[features]
    y = df["action_encoded"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        max_depth=12
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\n✅ Model Training Completed")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    joblib.dump(model, "models/behavior_model.pkl")
    joblib.dump(action_encoder, "models/action_encoder.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    # Save feature encoders too
    joblib.dump(platform_encoder, "models/platform_encoder.pkl")
    joblib.dump(device_encoder, "models/device_encoder.pkl")
    joblib.dump(country_encoder, "models/country_encoder.pkl")
    joblib.dump(prev_action_encoder, "models/prev_action_encoder.pkl")

    print("\n✅ Model saved in models/ folder")

if __name__ == "__main__":
    train_behavior_model()
