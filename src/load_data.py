import pandas as pd
import logging

logging.getLogger("codecarbon").setLevel(logging.CRITICAL)


def load_data(path: str = "CMaps/train_FD001.txt") -> pd.DataFrame:
    """Load the CMAPs training file and return a DataFrame.

    Args:
        path: Relative or absolute path to the training file.

    Returns:
        pd.DataFrame: loaded dataframe with appropriate column names.
    """
    columns = ['unit', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + [f'sensor_{i}' for i in range(1, 22)]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=columns,
        engine="python",
    )

    return df


if __name__ == "__main__":
    df = load_data()
    print("Loaded data shape:", df.shape)