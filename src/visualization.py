"""Plotting and geospatial visualization utilities for the ESA air quality project."""
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.preprocessing import GIOS_LABELS, add_gios_category

PRIMARY_GREEN = "#00693C"
LIGHT_GREEN = "#5BA882"
ACCENT_RED = "#A71930"
DARK_GRAY = "#1E1E1E"
GIOS_COLORS = ["#00693C", "#5EA985", "#DFC972", "#C98A1A", "#A85C19", "#A71930"]

_POLAND_GDF = None
POLAND_GEOJSON_PATH = Path(__file__).resolve().parent.parent / "data" / "external" / "poland.geojson"


def load_poland_boundary() -> gpd.GeoDataFrame:
    """Load Poland's boundary from local GeoJSON cache, downloading once if missing."""
    global _POLAND_GDF
    if _POLAND_GDF is not None:
        return _POLAND_GDF

    if POLAND_GEOJSON_PATH.exists():
        _POLAND_GDF = gpd.read_file(POLAND_GEOJSON_PATH)
    else:
        world = gpd.read_file(
            "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
        )
        _POLAND_GDF = world[world["ADMIN"] == "Poland"][["ADMIN", "geometry"]]
        POLAND_GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        _POLAND_GDF.to_file(POLAND_GEOJSON_PATH, driver="GeoJSON")

    return _POLAND_GDF


def _finalize_plot(fig: plt.Figure, save_path: Path | None = None) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_distributions(
    df: pd.DataFrame,
    var_specs: list[tuple[str, str]],
    fig_title: str,
    figsize: tuple[float, float] = (12, 9),
    save_path: Path | None = None,
) -> None:
    """Plot side-by-side histograms (with KDE) and boxplots for selected variables."""
    fig, axes = plt.subplots(len(var_specs), 2, figsize=figsize, facecolor="white")
    if len(var_specs) == 1:
        axes = np.array([axes])
    fig.suptitle(fig_title, fontsize=13, fontweight="bold", y=1.01)

    for i, (col, label) in enumerate(var_specs):
        name_only = label.split(" [")[0]
        series = df[col].dropna()
        skew_val = series.skew()

        sns.histplot(
            series, kde=True, bins=30, ax=axes[i, 0],
            color=LIGHT_GREEN, edgecolor="white", line_kws={"lw": 2},
        )
        if axes[i, 0].lines:
            axes[i, 0].lines[0].set_color(PRIMARY_GREEN)
        axes[i, 0].set_title(f"Distribution: {name_only} (skewness: {skew_val:.2f})", fontsize=11)
        axes[i, 0].set_xlabel(label)
        axes[i, 0].set_ylabel("Count")

        sns.boxplot(
            x=series, ax=axes[i, 1], color=ACCENT_RED, width=0.45,
            flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "none", "markeredgecolor": DARK_GRAY},
        )
        axes[i, 1].set_title(f"Boxplot: {name_only}", fontsize=11)
        axes[i, 1].set_xlabel(label)

    plt.tight_layout()
    _finalize_plot(fig, save_path)


def plot_postal_regions_map(df: pd.DataFrame, save_path: Path | None = None) -> None:
    """Plot 1-digit Polish postal districts over Poland's boundary."""
    poland = load_poland_boundary()
    plot_df = df.copy()
    plot_df["POST_DISTRICT"] = plot_df["POST_CODE"].str[0]

    fig, ax = plt.subplots(figsize=(9, 8), facecolor="white")
    poland.plot(ax=ax, color="#F8F9FA", edgecolor=DARK_GRAY, linewidth=1.0, zorder=1)
    sns.scatterplot(
        data=plot_df.sort_values("POST_DISTRICT"),
        x="LONGITUDE", y="LATITUDE", hue="POST_DISTRICT",
        palette="tab10", s=24, alpha=0.85, edgecolor="none", ax=ax, zorder=2,
    )
    ax.legend(title="Postal District\n(1st digit)", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    ax.set_aspect(1 / np.cos(np.radians(52)))
    ax.set_title("Spatial Distribution of Postal Districts in Poland", fontsize=12, fontweight="bold")
    ax.set_xlabel("Longitude [°E]")
    ax.set_ylabel("Latitude [°N]")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    _finalize_plot(fig, save_path)


def plot_pm25_map(df: pd.DataFrame, timestamp_label: str = "2026-11-14, 20:00", save_path: Path | None = None) -> None:
    """Plot spatial distribution of PM2.5 concentrations across Poland (clipped at 120 µg/m³)."""
    poland = load_poland_boundary()
    cmap_smog = LinearSegmentedColormap.from_list("smog_cmap", [PRIMARY_GREEN, "#DFC972", "#C98A1A", ACCENT_RED])

    fig, ax = plt.subplots(figsize=(9, 8), facecolor="white")
    poland.plot(ax=ax, color="#F8F9FA", edgecolor=DARK_GRAY, linewidth=1.0, zorder=1)
    sc = ax.scatter(
        df["LONGITUDE"], df["LATITUDE"], c=df["PM25_AVG"],
        cmap=cmap_smog, vmin=0, vmax=120, s=22, alpha=0.85, edgecolors="none", zorder=2,
    )
    cbar = plt.colorbar(sc, ax=ax, shrink=0.82, pad=0.03, extend="max")
    cbar.set_label("PM2.5 Concentration [µg/m³] (clipped at 120)", fontsize=10.5)
    ax.set_aspect(1 / np.cos(np.radians(52)))
    ax.set_title(f"Spatial Distribution of PM2.5 in Poland ({timestamp_label})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Longitude [°E]")
    ax.set_ylabel("Latitude [°N]")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    _finalize_plot(fig, save_path)


def plot_gios_distribution(df: pd.DataFrame, save_path: Path | None = None) -> None:
    """Bar chart of station counts across the 6 Polish Air Quality Index (GIOŚ) categories."""
    categories = add_gios_category(df)
    counts = categories.value_counts().reindex(GIOS_LABELS)
    total = len(df)

    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="white")
    bars = ax.bar(counts.index, counts.values, color=GIOS_COLORS, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 12,
            f"{val} ({val / total * 100:.1f}%)",
            ha="center", va="bottom", fontweight="bold", fontsize=10, color=DARK_GRAY,
        )
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title("Distribution of Monitoring Stations by Polish Air Quality Index (GIOŚ)", fontsize=12, fontweight="bold")
    ax.set_xlabel("GIOŚ Air Quality Category (PM2.5 range in µg/m³)", fontsize=11)
    ax.set_ylabel("Number of Stations", fontsize=11)
    ax.grid(axis="x", visible=False)
    plt.tight_layout()
    _finalize_plot(fig, save_path)


def plot_correlation_matrices(df: pd.DataFrame, save_path: Path | None = None) -> None:
    """Side-by-side lower-triangle Pearson and Spearman correlation heatmaps."""
    col_map = {
        "LATITUDE": "Latitude",
        "LONGITUDE": "Longitude",
        "HUMIDITY_AVG": "Humidity",
        "PRESSURE_AVG": "Pressure",
        "TEMPERATURE_AVG": "Temperature",
        "DEW_POINT": "Dew Point",
        "PM10_AVG": "PM10",
        "PM25_AVG": "PM2.5",
    }
    df_corr = df[list(col_map.keys())].rename(columns=col_map)
    corr_p = df_corr.corr(method="pearson")
    corr_s = df_corr.corr(method="spearman")
    mask = np.triu(np.ones_like(corr_p, dtype=bool), k=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, facecolor="white")
    cbar_ax = fig.add_axes([0.92, 0.18, 0.018, 0.68])

    for idx, (mat, title) in enumerate([
        (corr_p, "a) Pearson Correlation (Linear)"),
        (corr_s, "b) Spearman Correlation (Monotonic)"),
    ]):
        sns.heatmap(
            mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            center=0, square=True, linewidths=0.6, ax=axes[idx],
            cbar=(idx == 1), cbar_ax=(cbar_ax if idx == 1 else None),
            annot_kws={"size": 9.5},
        )
        axes[idx].set_title(title, fontsize=12, fontweight="bold", pad=10)
        axes[idx].tick_params(axis="x", rotation=45)

    fig.subplots_adjust(right=0.90, wspace=0.08)
    _finalize_plot(fig, save_path)


def plot_bivariate_relationships(df: pd.DataFrame, save_path: Path | None = None) -> None:
    """Plot PM2.5 vs. Temperature (with LOWESS) and PM2.5 vs. PM10 collinearity."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")

    # Left: PM2.5 vs. Temperature + LOWESS
    sns.scatterplot(
        data=df, x="TEMPERATURE_AVG", y="PM25_AVG", ax=axes[0],
        color=PRIMARY_GREEN, alpha=0.38, s=28, edgecolor=PRIMARY_GREEN, linewidth=0.4,
    )
    lw = lowess(df["PM25_AVG"], df["TEMPERATURE_AVG"], frac=0.35)
    axes[0].plot(lw[:, 0], lw[:, 1], color=ACCENT_RED, lw=2.5, label="LOWESS curve (frac = 0.35)")
    axes[0].set_ylim(bottom=0)
    axes[0].set_title("a) PM2.5 Concentration vs. Air Temperature", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Air Temperature [°C]")
    axes[0].set_ylabel("PM2.5 Concentration [µg/m³]")
    axes[0].legend(frameon=True)

    # Right: PM10 vs. PM2.5 collinearity
    r_val = df["PM10_AVG"].corr(df["PM25_AVG"])
    sns.regplot(
        data=df, x="PM10_AVG", y="PM25_AVG", ax=axes[1],
        scatter_kws={"color": PRIMARY_GREEN, "alpha": 0.4, "s": 28},
        line_kws={"color": ACCENT_RED, "lw": 2.2, "label": f"Linear fit (r = {r_val:.2f})"},
    )
    max_val = max(df["PM10_AVG"].max(), df["PM25_AVG"].max())
    axes[1].plot(
        [0, max_val], [0, max_val], linestyle="--", color=DARK_GRAY, lw=1.3, alpha=0.75,
        label="Physical boundary (PM2.5 = PM10)",
    )
    axes[1].set_xlim(0, max_val * 1.03)
    axes[1].set_ylim(0, max_val * 1.03)
    axes[1].set_title(f"b) Collinearity of PM10 and PM2.5 (r = {r_val:.2f})", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("PM10 Concentration [µg/m³]")
    axes[1].set_ylabel("PM2.5 Concentration [µg/m³]")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    _finalize_plot(fig, save_path)


def plot_gios_profiles(df: pd.DataFrame, save_path: Path | None = None) -> None:
    """Boxplots of Temperature, Latitude, and Pressure across GIOŚ air quality categories."""
    plot_df = df.copy()
    plot_df["GIOS_CLASS"] = add_gios_category(plot_df)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), facecolor="white")
    profile_vars = [
        ("TEMPERATURE_AVG", "a) Air Temperature", "Air Temperature [°C]"),
        ("LATITUDE", "b) Latitude", "Latitude [°N]"),
        ("PRESSURE_AVG", "c) Atmospheric Pressure", "Atmospheric Pressure [hPa]"),
    ]

    for ax, (col, title, ylabel) in zip(axes, profile_vars):
        sns.boxplot(
            data=plot_df, x="GIOS_CLASS", y=col, hue="GIOS_CLASS",
            dodge=False, palette=GIOS_COLORS, width=0.52, ax=ax,
            flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": "none", "markeredgecolor": DARK_GRAY},
        )
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(axis="x", labelsize=9.2, rotation=25)
        ax.grid(axis="x", visible=False)

    fig.supxlabel("GIOŚ Air Quality Category (PM2.5 range in µg/m³)", fontsize=11.5, y=0.01)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    _finalize_plot(fig, save_path)