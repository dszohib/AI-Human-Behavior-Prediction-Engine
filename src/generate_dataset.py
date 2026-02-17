import os
import random
import pandas as pd
from datetime import datetime, timedelta

def generate_user_activity_dataset(output_path="data/user_activity_logs.csv", n_users=200, n_rows=8000):
    os.makedirs("data", exist_ok=True)

    actions = ["scroll", "click", "like", "comment", "search", "watch_video", "share", "purchase"]
    platforms = ["Instagram", "YouTube", "Google", "Netflix", "Amazon", "LinkedIn"]
    devices = ["mobile", "desktop", "tablet"]
    countries = ["India", "UAE", "Saudi", "USA", "UK", "Canada"]

    data = []
    start_time = datetime.now() - timedelta(days=30)

    for _ in range(n_rows):
        user_id = random.randint(1, n_users)
        timestamp = start_time + timedelta(minutes=random.randint(1, 43200))  # 30 days
        platform = random.choice(platforms)
        device = random.choice(devices)
        country = random.choice(countries)

        session_length = random.randint(1, 60)
        time_spent = random.randint(3, 900)

        action = random.choices(
            actions,
            weights=[35, 20, 10, 8, 12, 20, 6, 4],
            k=1
        )[0]

        previous_action = random.choice(actions)

        hour = timestamp.hour
        is_night = 1 if hour >= 22 or hour <= 5 else 0

        # Churn simulation logic
        churn_probability = 0.05
        if time_spent < 20:
            churn_probability += 0.15
        if action == "scroll" and session_length < 5:
            churn_probability += 0.10

        churned = 1 if random.random() < churn_probability else 0

        data.append({
            "user_id": user_id,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": platform,
            "device": device,
            "country": country,
            "session_length": session_length,
            "time_spent_seconds": time_spent,
            "previous_action": previous_action,
            "action": action,
            "is_night": is_night,
            "churned": churned
        })

    df = pd.DataFrame(data)
    df = df.sort_values(by=["user_id", "timestamp"])
    df.to_csv(output_path, index=False)

    print(f"✅ Dataset generated successfully: {output_path}")
    print(f"Rows: {len(df)} | Users: {n_users}")

if __name__ == "__main__":
    generate_user_activity_dataset()
