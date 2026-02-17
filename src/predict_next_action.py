import os
import pandas as pd
import joblib

def predict_next_action(output_file="outputs/behavior_predictions.csv"):
    if not os.path.exists("models/behavior_model.pkl"):
        raise FileNotFoundError("❌ Model not found. Run train_model.py first.")

    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv("data/user_activity_logs.csv")

    model = joblib.load("models/behavior_model.pkl")
    action_encoder = joblib.load("models/action_encoder.pkl")
    scaler = joblib.load("models/scaler.pkl")

    platform_encoder = joblib.load("models/platform_encoder.pkl")
    device_encoder = joblib.load("models/device_encoder.pkl")
    country_encoder = joblib.load("models/country_encoder.pkl")
    prev_action_encoder = joblib.load("models/prev_action_encoder.pkl")

    # Encode
    df["platform_encoded"] = platform_encoder.transform(df["platform"])
    df["device_encoded"] = device_encoder.transform(df["device"])
    df["country_encoded"] = country_encoder.transform(df["country"])
    df["previous_action_encoded"] = prev_action_encoder.transform(df["previous_action"])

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
    X_scaled = scaler.transform(X)

    pred_encoded = model.predict(X_scaled)
    pred_action = action_encoder.inverse_transform(pred_encoded)

    df["predicted_next_action"] = pred_action

    df.to_csv(output_file, index=False)

    print(f"✅ Predictions saved to: {output_file}")
    return df

if __name__ == "__main__":
    predict_next_action()
