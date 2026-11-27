"""Data loading, cleaning, and feature engineering utilities for the ESA air quality dataset."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler

GIOS_BINS = [-np.inf, 13, 35, 55, 75, 110, np.inf]
GIOS_LABELS = [
    "Very Good\n(≤ 13)",
    "Good\n(13–35]",
    "Moderate\n(35–55]",
    "Sufficient\n(55–75]",
    "Bad\n(75–110]",
    "Very Bad\n(> 110)",
]

METEO_IMPUTE_COLS = [
    "LATITUDE",
    "LONGITUDE",
    "HUMIDITY_AVG",
    "PRESSURE_AVG",
    "TEMPERATURE_AVG",
]


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load raw ESA dataset with cp1250 encoding, preserving uppercase column names."""
    return pd.read_csv(filepath, encoding="cp1250")


def drop_redundant_and_corrupted_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifiers, corrupted text columns, postal codes, and zero-variance timestamp."""
    cols_to_drop = ["NAME", "STREET", "CITY", "POST_CODE", "POST_REGION", "TIMESTAMP"]
    return df.drop(columns=cols_to_drop, errors="ignore")


def clean_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove corrupted rows and mark physically impossible meteorological readings
    as NaN while preserving valid extreme smog values and mountain station readings.
    """
    df_clean = df.drop_duplicates().copy()

    # Drop rows missing particulate matter readings (unreliable sensor / target)
    df_clean = df_clean.dropna(subset=["PM10_AVG", "PM25_AVG"])

    # Indoor sensors (temp > 15°C on a Nov evening) + invalid PM readings
    err_temp = df_clean["TEMPERATURE_AVG"] > 15
    err_pm_zero = (df_clean["PM10_AVG"] == 0) | (df_clean["PM25_AVG"] == 0)
    err_pm_inv = df_clean["PM25_AVG"] > df_clean["PM10_AVG"]
    df_clean = df_clean[~(err_temp | err_pm_zero | err_pm_inv)].copy()

    # Physically impossible humidity (< 30%) -> NaN for imputation
    df_clean.loc[df_clean["HUMIDITY_AVG"] < 30, "HUMIDITY_AVG"] = np.nan

    # Spatial check for pressure using 7 nearest neighbors (Haversine distance on sphere)
    coords_rad = np.radians(df_clean[["LATITUDE", "LONGITUDE"]].values)
    tree = BallTree(coords_rad, metric="haversine")
    _, indices = tree.query(coords_rad, k=8)

    pressures = df_clean["PRESSURE_AVG"].values
    p_diff = np.full(len(df_clean), np.nan)

    for i in range(len(df_clean)):
        if np.isnan(pressures[i]):
            continue
        # Exclude self (index 0) and take up to 7 valid neighbor readings
        nb_vals = pressures[indices[i, 1:]]
        nb_vals = nb_vals[~np.isnan(nb_vals)]
        if len(nb_vals) > 0:
            p_diff[i] = pressures[i] - np.median(nb_vals)

    err_press = (df_clean["PRESSURE_AVG"] > 1045) | (pd.Series(p_diff, index=df_clean.index) < -40)
    df_clean.loc[err_press, "PRESSURE_AVG"] = np.nan

    return drop_redundant_and_corrupted_cols(df_clean)


def impute_weather_for_eda(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """
    Impute missing meteorological readings for EDA/visualization purposes only.
    For ML modeling, fit the imputer inside cross-validation.
    """
    df_out = df.copy()
    scaler = StandardScaler()
    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")

    scaled = scaler.fit_transform(df_out[METEO_IMPUTE_COLS])
    imputed = imputer.fit_transform(scaled)
    df_out[METEO_IMPUTE_COLS] = scaler.inverse_transform(imputed)
    return df_out


def add_dew_point(df: pd.DataFrame) -> pd.DataFrame:
    """Compute dew point temperature [°C] using the Magnus-Tetens formula."""
    df_out = df.copy()
    a, b = 17.27, 237.7
    alpha = ((a * df_out["TEMPERATURE_AVG"]) / (b + df_out["TEMPERATURE_AVG"])) + np.log(
        df_out["HUMIDITY_AVG"] / 100.0
    )
    df_out["DEW_POINT"] = (b * alpha) / (a - alpha)
    return df_out


def add_gios_category(df: pd.DataFrame, col: str = "PM25_AVG") -> pd.Series:
    """Map PM2.5 concentrations to the 6 official Polish Air Quality Index (GIOŚ) classes."""
    return pd.cut(df[col], bins=GIOS_BINS, labels=GIOS_LABELS, right=True)