import pandas as pd
from sklearn.preprocessing import MinMaxScaler

try:
    import pandera as pa
    from pandera import Column, DataFrameSchema, Check
    _PANDERA_AVAILABLE = True
except Exception:
    _PANDERA_AVAILABLE = False


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RUL"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def validate_dataframe(df: pd.DataFrame) -> bool:
    """Optionally validate input dataframe schema using pandera.

    Returns True if validation passes or pandera is not installed.
    """
    if not _PANDERA_AVAILABLE:
        return True

    sensors = [f"sensor_{i}" for i in range(1, 22)]
    schema = DataFrameSchema(
        {
            "unit": Column(int, Check(lambda s: s.gt(0))),
            "cycle": Column(int, Check(lambda s: s.gt(-1))),
            **{c: Column(float, nullable=False) for c in sensors},
        },
        coerce=True,
    )

    schema.validate(df, lazy=True)
    return True


def get_features_and_target(df: pd.DataFrame):
    df = compute_rul(df)

    # drop columns which are unneeded for modeling
    drop_cols = [
        "unit",
        "cycle",
        "RUL",
        "op_setting_3",
        "sensor_1",
        "sensor_5",
        "sensor_6",
        "sensor_10",
        "sensor_16",
        "sensor_18",
        "sensor_19",
    ]

    X = df.drop(columns=drop_cols, errors="ignore")
    y = df["RUL"]

    # missing vals with mean
    X = X.fillna(X.mean())

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler


if __name__ == "__main__":
    # quick local run
    try:
        from load_data import load_data
    except Exception:
        from src.load_data import load_data

    df = load_data()
    print("Validating input...", validate_dataframe(df))
    X_scaled, y, _ = get_features_and_target(df)
    print("Scaled feature shape:", X_scaled.shape)
    print("Target (RUL) stats:\n", y.describe())
