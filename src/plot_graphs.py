import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_graphs():
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv("outputs/behavior_predictions.csv")

    # Action Distribution
    plt.figure(figsize=(10, 6))
    df["predicted_next_action"].value_counts().plot(kind="bar")
    plt.title("Predicted Next Action Distribution")
    plt.xlabel("Predicted Action")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.abspath("outputs/action_distribution.png"))
    plt.close()

    # Churn Distribution
    plt.figure(figsize=(7, 5))
    df["churned"].value_counts().plot(kind="bar")
    plt.title("Churn Distribution")
    plt.xlabel("Churned (0=No, 1=Yes)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.abspath("outputs/churn_distribution.png"))
    plt.close()

    print("✅ Graphs saved in outputs/ folder")

if __name__ == "__main__":
    plot_graphs()
