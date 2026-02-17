import pandas as pd
from src import preprocess as ps


def make_sample_df():
    # build a minimal synthetic dataframe matching expected columns
    rows = []
    for unit in range(1, 4):
        for cycle in range(1, 6):
            row = {
                "unit": unit,
                "cycle": cycle,
                "op_setting_1": 0.1,
                "op_setting_2": 0.2,
                "op_setting_3": 0.3,
            }
            for i in range(1, 22):
                row[f"sensor_{i}"] = float(i) * 0.01
            rows.append(row)

    return pd.DataFrame(rows)


def test_get_features_and_target_shape():
    df = make_sample_df()
    X_scaled, y, scaler = ps.get_features_and_target(df)
    assert X_scaled.shape[0] == y.shape[0]
    assert X_scaled.ndim == 2
