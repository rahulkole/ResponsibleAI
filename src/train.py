import time
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from codecarbon import EmissionsTracker
import mlflow
from mlflow import sklearn as mlflow_sklearn


try:
    # prefer package imports when run as module
    from src import preprocess as ps
    from src.load_data import load_data
except Exception:
    import preprocess as ps
    from load_data import load_data


def main(data_path: str = "CMaps/train_FD001.txt"):
    df = load_data(data_path)

    # optional validation
    try:
        ps.validate_dataframe(df)
    except Exception as e:
        print("Data validation failed:", e)

    X, y, _ = ps.get_features_and_target(df)

    # Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Models
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_name", name)
            if name == "RandomForest":
                mlflow.log_param("n_estimators", 100)

            # Track CO² emissions
            tracker = EmissionsTracker(project_name=name)
            tracker.start()

            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time

            emissions = tracker.stop()
            if emissions is None:
                emissions = 0.0

            # Predictions
            y_pred = model.predict(X_test)

            # Metrics
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)

            # Log metrics
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("training_time_sec", training_time)
            mlflow.log_metric("co2_emissions_kg", emissions)

            # Log model
            mlflow_sklearn.log_model(model, artifact_path="model")

            # Attempt to register model if possible
            try:
                run_id = mlflow.active_run().info.run_id
                artifact_uri = f"runs:/{run_id}/model"
                registered = mlflow.register_model(artifact_uri, f"{name}_model")
                mlflow.log_param("registered_model_name", registered.name)
            except Exception as e:
                print("Model registry unavailable or registration failed:", e)

            # Store comparison results
            results.append({
                "Model": name,
                "MAE": mae,
                "MSE": mse,
                "Training Time (s)": training_time,
                "CO2 Emissions (kg)": emissions,
            })

    # Save comparison
    results_df = pd.DataFrame(results)
    results_df.to_csv("metrics/model_comparison.csv", index=False)
    mlflow.log_artifact("metrics/model_comparison.csv")


if __name__ == "__main__":
    main()
