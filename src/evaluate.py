import pandas as pd
import json
import matplotlib.pyplot as plt
import mlflow


RESULTS_PATH = "metrics/model_comparison.csv"


def main(results_path: str = RESULTS_PATH):
    results_df = pd.read_csv(results_path)

    # Plot: Accuracy vs CO₂
    plt.figure(figsize=(8, 6))
    for _, row in results_df.iterrows():
        plt.scatter(row["CO2 Emissions (kg)"], row["MAE"], s=150, label=row["Model"])

    plt.xlabel("CO₂ Emissions (kg)")
    plt.ylabel("MAE")
    plt.title("Responsible AI: Accuracy vs Environmental Impact")
    plt.legend()
    plt.grid(True)

    PLOT_PATH = "metrics/accuracy_vs_co2.png"
    plt.savefig(PLOT_PATH, bbox_inches="tight")
    plt.close()

    try:
        mlflow.log_artifact(PLOT_PATH)
    except Exception:
        print("MLflow not configured; skipping artifact log for plot")

    # metrics
    results_df["mae_per_co2"] = results_df["MAE"] / (results_df["CO2 Emissions (kg)"] + 1e-8)

    best_tradeoff = results_df.sort_values("mae_per_co2").iloc[0]
    try:
        mlflow.log_metric("best_mae_per_co2", best_tradeoff["mae_per_co2"])
    except Exception:
        print("MLflow not configured; skipping metric log")

    # Interpretation
    interpretation = {}
    for _, row in results_df.iterrows():
        interpretation[row["Model"]] = {
            "MAE": row["MAE"],
            "CO2_kg": row["CO2 Emissions (kg)"],
            "training_time_sec": row["Training Time (s)"]
        }

    interpretation["conclusion"] = (
        "Responsible AI requires balancing accuracy and environmental impact. "
        "When performance differences are small, lower-emission models may be preferred."
    )

    REPORT_PATH = "metrics/evaluation_report.json"
    with open(REPORT_PATH, "w") as f:
        json.dump(interpretation, f, indent=2)

    try:
        mlflow.log_artifact(REPORT_PATH)
    except Exception:
        print("MLflow not configured; skipping artifact log for report")


if __name__ == "__main__":
    main()
