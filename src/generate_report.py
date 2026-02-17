import os
import pandas as pd

def generate_report():
    os.makedirs("outputs", exist_ok=True)

    prediction_file = "outputs/behavior_predictions.csv"

    if not os.path.exists(prediction_file):
        raise FileNotFoundError("❌ outputs/behavior_predictions.csv not found. Run predict_next_action.py first.")

    df = pd.read_csv(prediction_file)

    total_rows = len(df)

    top_platform = df["platform"].value_counts().idxmax()
    top_action = df["predicted_next_action"].value_counts().idxmax()
    churn_rate = df["churned"].mean() * 100

    report_path = "outputs/behavior_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=========================================\n")
        f.write("      AI HUMAN BEHAVIOR REPORT\n")
        f.write("=========================================\n\n")

        f.write(f"Total User Actions Analyzed: {total_rows}\n")
        f.write(f"Most Active Platform: {top_platform}\n")
        f.write(f"Most Predicted Next Action: {top_action}\n")
        f.write(f"Overall Churn Rate: {churn_rate:.2f}%\n\n")

        f.write("Insights:\n")
        if churn_rate > 20:
            f.write("- High churn risk detected. Improve user engagement.\n")
        else:
            f.write("- Churn rate is moderate/low.\n")

        f.write("\n=========================================\n")
        f.write("Report generated successfully.\n")

    print(f"✅ Report generated: {report_path}")

if __name__ == "__main__":
    generate_report()
