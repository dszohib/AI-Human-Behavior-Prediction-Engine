import os

def run_pipeline():
    if not os.path.exists("data/user_activity_logs.csv"):
        print("⚠️ Dataset missing. Generating dataset...")
        os.system("python generate_dataset.py")

    if not os.path.exists("models/behavior_model.pkl"):
        print("⚠️ Model missing. Training model...")
        os.system("python train_model.py")

    print("✅ Predicting next actions...")
    os.system("python predict_next_action.py")

    print("✅ Clustering users...")
    os.system("python clustering.py")

    print("✅ Generating report...")
    os.system("python generate_report.py")

    print("✅ Plotting graphs...")
    os.system("python plot_graphs.py")

    print("\n🔥 AI Human Behavior Prediction Engine Completed Successfully!")

if __name__ == "__main__":
    run_pipeline()
