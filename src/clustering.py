import os
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def cluster_users(output_file="outputs/user_clusters.csv"):
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv("data/user_activity_logs.csv")

    user_summary = df.groupby("user_id").agg({
        "session_length": "mean",
        "time_spent_seconds": "mean",
        "churned": "mean",
        "is_night": "mean"
    }).reset_index()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(user_summary[["session_length", "time_spent_seconds", "churned", "is_night"]])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    user_summary["cluster"] = kmeans.fit_predict(X_scaled)

    user_summary.to_csv(output_file, index=False)

    joblib.dump(kmeans, "models/kmeans_model.pkl")
    joblib.dump(scaler, "models/cluster_scaler.pkl")

    print(f"✅ User clusters saved: {output_file}")
    return user_summary

if __name__ == "__main__":
    cluster_users()
