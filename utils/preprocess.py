import pandas as pd
import numpy as np

def engineer_features(df):

    df = df.copy()

    df["Rainfall_Temperature"] = (
        df["Rainfall_mm"] *
        df["Temperature_C"]
    )

    df["Rainfall_Risk"] = (
        df["Rainfall_mm"] *
        df["Environmental_Risk"]
    )

    df["Rainfall_per_Risk"] = (
        df["Rainfall_mm"] /
        (df["Environmental_Risk"] + 1)
    )

    df["Temperature_Risk"] = (
        df["Temperature_C"] *
        df["Environmental_Risk"]
    )

    df["Rainfall_Squared"] = (
        df["Rainfall_mm"] ** 2
    )

    df["Temperature_Squared"] = (
        df["Temperature_C"] ** 2
    )

    df["Log_Rainfall"] = np.log1p(
        df["Rainfall_mm"]
    )

    return df