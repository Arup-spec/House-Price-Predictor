"""Exploratory Data Analysis (EDA) module for the House Price Prediction System.

Generates publication-ready visualizations saved to `reports/visualizations/`
and prints/saves a factual statistical summary (`reports/eda_summary.txt`).

Important:
- Raw data in `data/house_data.csv` is never modified.
- Exact duplicate rows are removed in-memory for EDA distributions so counts
  and averages are not skewed by repeated listings.
- Disguised missing values (`9` in amenity columns) are converted to `NaN`
  strictly in-memory for accurate missing-value and correlation analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless / Windows CLI runs

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    AMENITY_COLUMNS,
    AMENITY_MISSING_SENTINEL,
    CITY_COLUMN,
    LOCATION_COLUMN,
    REPORTS_DIR,
    TARGET_COLUMN,
    VISUALIZATIONS_DIR,
)
from src.data_utils import load_dataset

# Consistent visual theme across all saved figures
sns.set_theme(style="whitegrid", palette="colorblind", font_scale=1.05)
plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
    }
)


def prepare_eda_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create a read-only analysis copy with duplicates removed and sentinels decoded."""
    df = raw_df.drop_duplicates().copy()
    present_amenities = [col for col in AMENITY_COLUMNS if col in df.columns]
    if present_amenities:
        df[present_amenities] = df[present_amenities].replace(AMENITY_MISSING_SENTINEL, np.nan)
        df["AmenitiesDisclosed"] = df[present_amenities[0]].notna().astype(int)
        df["AmenityCount"] = df[present_amenities].sum(axis=1, min_count=1)
    df["PriceLakhs"] = df[TARGET_COLUMN] / 1e5
    df["Log10Price"] = np.log10(df[TARGET_COLUMN])
    df["PricePerSqFt"] = df[TARGET_COLUMN] / df["Area"]
    df["CityLocation"] = df[CITY_COLUMN].astype(str) + " - " + df[LOCATION_COLUMN].astype(str)
    return df


def plot_missing_values(raw_df: pd.DataFrame, eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Compare explicit NaNs vs disguised sentinel `9` missingness by city."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Raw explicit NaNs vs sentinel-9 rows across the dataset
    present_amenities = [col for col in AMENITY_COLUMNS if col in raw_df.columns]
    n_total = len(eda_df)
    explicit_nulls = int(eda_df[[TARGET_COLUMN, "Area", "No. of Bedrooms", CITY_COLUMN, LOCATION_COLUMN]].isna().sum().sum())
    sentinel_rows = int(eda_df[present_amenities[0]].isna().sum()) if present_amenities else 0
    disclosed_rows = n_total - sentinel_rows

    categories = ["Explicit NaNs\n(Core Cols)", "Undisclosed (9->NaN)\n(Amenity Cols)", "Fully Disclosed\n(Amenity Cols)"]
    values = [explicit_nulls, sentinel_rows, disclosed_rows]
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    bars = axes[0].bar(categories, values, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Explicit NaNs vs. Disguised Missing Values (Deduplicated)")
    axes[0].set_ylabel("Count (Rows / Cells)")
    for bar, val in zip(bars, values):
        pct = f" ({val / n_total * 100:.1f}%)" if val > 0 else ""
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + n_total * 0.02,
            f"{val:,}{pct}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(0, n_total * 1.18)

    # Panel 2: Sentinel missingness rate by city (shows MNAR pattern)
    city_missing = (
        eda_df.groupby(CITY_COLUMN)[present_amenities[0]]
        .apply(lambda s: s.isna().mean() * 100)
        .sort_values(ascending=True)
    )
    city_bars = axes[1].barh(city_missing.index, city_missing.values, color="#F58518", edgecolor="black", linewidth=0.6)
    axes[1].set_title("Amenity Missingness Rate (Sentinel 9) by City")
    axes[1].set_xlabel("% of Listings with Undisclosed Amenities")
    axes[1].set_xlim(0, 115)
    for bar, val in zip(city_bars, city_missing.values):
        axes[1].text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9.5, fontweight="bold")

    fig.suptitle("Missing Value Analysis (Revealing Hidden MNAR Sentinel 9)", fontsize=14, fontweight="bold", y=1.02)
    path = out_dir / "01_missing_values_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_price_distribution(eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot raw Price distribution (focused <= 5 Cr) alongside log10(Price)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Raw price (capped visually at 500 Lakhs = 5 Cr for readability, annotation notes tail)
    core_prices = eda_df.loc[eda_df["PriceLakhs"] <= 500, "PriceLakhs"]
    n_tail = int((eda_df["PriceLakhs"] > 500).sum())
    sns.histplot(core_prices, bins=50, kde=True, color="#4C78A8", ax=axes[0])
    axes[0].axvline(eda_df["PriceLakhs"].median(), color="#E45756", linestyle="--", linewidth=1.8, label=f"Median: {eda_df['PriceLakhs'].median():.1f} L")
    axes[0].axvline(eda_df["PriceLakhs"].mean(), color="#F58518", linestyle=":", linewidth=2.0, label=f"Mean: {eda_df['PriceLakhs'].mean():.1f} L")
    axes[0].set_title(f"Raw Price Distribution (<= INR 5 Cr; {n_tail:,} rows > 5 Cr)")
    axes[0].set_xlabel("Price (INR Lakhs)")
    axes[0].set_ylabel("Number of Properties")
    axes[0].legend(loc="lower right", frameon=True)

    # Right: Log10-transformed price (all rows included)
    sns.histplot(eda_df["Log10Price"], bins=50, kde=True, color="#54A24B", ax=axes[1])
    axes[1].set_title("Log10(Price in INR) Distribution (All Listings)")
    axes[1].set_xlabel("log10(Price in INR)  [6.0 = 10 Lakh | 7.0 = 1 Cr | 8.0 = 10 Cr]")
    axes[1].set_ylabel("Number of Properties")

    fig.suptitle("Selling Price Distribution — Raw vs. Log-Transformed", fontsize=14, fontweight="bold", y=1.02)
    path = out_dir / "02_price_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_correlation_heatmap(eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot Pearson correlation matrix across core numerics and key amenities."""
    key_cols = [
        TARGET_COLUMN,
        "Log10Price",
        "Area",
        "No. of Bedrooms",
        "Resale",
        "AmenityCount",
        "CarParking",
        "LiftAvailable",
        "PowerBackup",
        "Gymnasium",
        "SwimmingPool",
        "ClubHouse",
        "AC",
        "24X7Security",
    ]
    available_cols = [c for c in key_cols if c in eda_df.columns]
    corr = eda_df[available_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Core Features & Key Disclosed Amenities)", pad=14)
    path = out_dir / "03_correlation_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_area_vs_price(eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Scatter plot of Area vs. Price colored by City (full range + zoomed core)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Full dataset on log-y scale
    sns.scatterplot(
        data=eda_df,
        x="Area",
        y="PriceLakhs",
        hue=CITY_COLUMN,
        alpha=0.4,
        s=18,
        edgecolor=None,
        ax=axes[0],
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Area vs. Price (All Listings, Log Price Scale)")
    axes[0].set_xlabel("Area (sq. ft.)")
    axes[0].set_ylabel("Price (INR Lakhs, log scale)")
    axes[0].legend(title="City", loc="lower right", frameon=True, fontsize=8.5)

    # Core market view (Area <= 5000, Price <= 500 Lakhs)
    core_df = eda_df[(eda_df["Area"] <= 5000) & (eda_df["PriceLakhs"] <= 500)]
    sns.scatterplot(
        data=core_df,
        x="Area",
        y="PriceLakhs",
        hue=CITY_COLUMN,
        alpha=0.35,
        s=16,
        edgecolor=None,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Core Market Zoom (Area <= 5,000 sqft, Price <= INR 5 Cr)")
    axes[1].set_xlabel("Area (sq. ft.)")
    axes[1].set_ylabel("Price (INR Lakhs)")

    fig.suptitle("Property Area vs. Selling Price Across 6 Indian Cities", fontsize=14, fontweight="bold", y=1.02)
    path = out_dir / "04_area_vs_price.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_bedroom_comparison(eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Compare Price distribution and listing counts by Number of Bedrooms."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    order = sorted(eda_df["No. of Bedrooms"].unique())
    sns.boxplot(
        data=eda_df,
        x="No. of Bedrooms",
        y="PriceLakhs",
        hue="No. of Bedrooms",
        order=order,
        palette="viridis",
        legend=False,
        showfliers=True,
        flierprops={"marker": ".", "alpha": 0.35, "markersize": 3},
        ax=axes[0],
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Price Distribution by Bedroom Count (Log Scale)")
    axes[0].set_xlabel("Number of Bedrooms (BHK)")
    axes[0].set_ylabel("Price (INR Lakhs, log scale)")

    counts = eda_df["No. of Bedrooms"].value_counts().reindex(order)
    bars = axes[1].bar(order, counts.values, color="#4C78A8", edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(order)
    axes[1].set_title("Listing Volume by Bedroom Count")
    axes[1].set_xlabel("Number of Bedrooms (BHK)")
    axes[1].set_ylabel("Number of Properties")
    for bar, val in zip(bars, counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + counts.max() * 0.015,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_ylim(0, counts.max() * 1.15)

    fig.suptitle("Bedroom-wise Selling Price & Volume Comparison", fontsize=14, fontweight="bold", y=1.02)
    path = out_dir / "05_bedroom_price_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_location_comparison(eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Compare city-level prices (mean & median) and top 15 premium localities."""
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 6.8), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.62})

    # Left: City mean vs median price (Lakhs)
    city_stats = (
        eda_df.groupby(CITY_COLUMN)["PriceLakhs"]
        .agg(["mean", "median"])
        .sort_values("median", ascending=True)
    )
    y_pos = np.arange(len(city_stats))
    height = 0.36
    axes[0].barh(y_pos - height / 2, city_stats["median"], height, label="Median Price", color="#4C78A8")
    axes[0].barh(y_pos + height / 2, city_stats["mean"], height, label="Mean Price", color="#F58518")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(city_stats.index)
    axes[0].set_xlabel("Price (INR Lakhs)")
    axes[0].set_title("City-wise Median vs. Mean Selling Price")
    axes[0].legend(loc="lower right", frameon=True)
    for i, (med, avg) in enumerate(zip(city_stats["median"], city_stats["mean"])):
        axes[0].text(med + 2, i - height / 2, f"{med:.1f} L", va="center", fontsize=8.5)
        axes[0].text(avg + 2, i + height / 2, f"{avg:.1f} L", va="center", fontsize=8.5)
    axes[0].set_xlim(0, city_stats["mean"].max() * 1.2)

    # Right: Top 15 localities by average price (minimum 30 listings for stability)
    loc_stats = (
        eda_df.groupby("CityLocation")["PriceLakhs"]
        .agg(["count", "mean"])
        .query("count >= 30")
        .nlargest(15, "mean")
        .sort_values("mean", ascending=True)
    )
    bars = axes[1].barh(loc_stats.index, loc_stats["mean"], color="#54A24B", edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("Average Price (INR Lakhs)")
    axes[1].set_title("Top 15 Premium Localities (Min. 30 Listings)")
    for bar, val, cnt in zip(bars, loc_stats["mean"], loc_stats["count"]):
        axes[1].text(val + 4, bar.get_y() + bar.get_height() / 2, f"{val:.1f} L (n={cnt})", va="center", fontsize=8)
    axes[1].set_xlim(0, loc_stats["mean"].max() * 1.32)

    fig.suptitle("City & Locality Price Comparison", fontsize=14, fontweight="bold", y=1.02)
    path = out_dir / "06_location_city_price_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_outliers(eda_df: pd.DataFrame, out_dir: Path) -> Path:
    """Visualize outliers in Price, Area, and Price/Sq.Ft. using boxplots."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    configs = [
        ("PriceLakhs", "Selling Price (INR Lakhs)", "#E45756"),
        ("Area", "Property Area (sq. ft.)", "#4C78A8"),
        ("PricePerSqFt", "Price per Sq.Ft. (INR/sqft)", "#F58518"),
    ]
    for ax, (col, label, color) in zip(axes, configs):
        sns.boxplot(x=eda_df[col], color=color, flierprops={"marker": "o", "alpha": 0.35, "markersize": 3}, ax=ax)
        ax.set_xscale("log")
        ax.set_xlabel(f"{label} [log scale]")
        q1, q3 = eda_df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        n_high = int((eda_df[col] > upper_fence).sum())
        ax.set_title(f"{col}\n({n_high:,} IQR high outliers)")

    fig.suptitle("Outlier Diagnostics (Log Scale — High Values Investigated, Not Blindly Dropped)", fontsize=13.5, fontweight="bold", y=1.03)
    path = out_dir / "07_outlier_visualization.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_summary_report(raw_df: pd.DataFrame, eda_df: pd.DataFrame, saved_paths: List[Path], report_path: Path) -> str:
    """Write a factual EDA summary grounded strictly in observed data."""
    pps = eda_df["PricePerSqFt"]
    n_low_err = int((pps < 800).sum())
    n_high_err = int((pps > 150000).sum())
    city_summary = (
        eda_df.groupby(CITY_COLUMN)
        .agg(
            Listings=(TARGET_COLUMN, "count"),
            MedianPriceLakhs=("PriceLakhs", "median"),
            MeanPriceLakhs=("PriceLakhs", "mean"),
            MedianArea=("Area", "median"),
            MedianPricePerSqFt=("PricePerSqFt", "median"),
        )
        .round(1)
        .sort_values("MedianPriceLakhs", ascending=False)
    )
    corr_with_log_price = (
        eda_df[[c for c in ["Area", "No. of Bedrooms", "Resale", "AmenityCount", "CarParking", "LiftAvailable", "SwimmingPool", "Gymnasium", "AC"] if c in eda_df.columns]]
        .corrwith(eda_df["Log10Price"])
        .sort_values(ascending=False)
        .round(3)
    )

    lines = [
        "=" * 74,
        "EXPLORATORY DATA ANALYSIS (EDA) SUMMARY REPORT",
        "=" * 74,
        f"Raw rows loaded                 : {len(raw_df):,}",
        f"Exact duplicate rows removed    : {len(raw_df) - len(eda_df):,} ({(len(raw_df) - len(eda_df)) / len(raw_df) * 100:.1f}%)",
        f"Unique rows analyzed            : {len(eda_df):,}",
        f"Unique (City, Location) pairs   : {eda_df['CityLocation'].nunique():,}",
        f"Price skewness (raw INR)        : {eda_df[TARGET_COLUMN].skew():.2f}",
        f"Price skewness (log10 INR)      : {eda_df['Log10Price'].skew():.2f}",
        f"Area skewness (sqft)            : {eda_df['Area'].skew():.2f}",
        f"Listings with Price/sqft < 800  : {n_low_err:,} ({n_low_err / len(eda_df) * 100:.2f}%)",
        f"Listings with Price/sqft > 1.5L : {n_high_err:,} ({n_high_err / len(eda_df) * 100:.2f}%)",
        "",
        "--- City-wise Summary (Deduplicated) ---",
        city_summary.to_string(),
        "",
        "--- Pearson Correlation with log10(Price) ---",
        corr_with_log_price.to_string(),
        "",
        "--- Saved Visualizations ---",
        *[f"  - {p}" for p in saved_paths],
        "=" * 74,
    ]
    report_text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def run_eda(out_dir: Path = VISUALIZATIONS_DIR) -> List[Path]:
    """Execute the full EDA pipeline and save all visualizations and summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_dataset()
    eda_df = prepare_eda_frame(raw_df)

    saved_paths = [
        plot_missing_values(raw_df, eda_df, out_dir),
        plot_price_distribution(eda_df, out_dir),
        plot_correlation_heatmap(eda_df, out_dir),
        plot_area_vs_price(eda_df, out_dir),
        plot_bedroom_comparison(eda_df, out_dir),
        plot_location_comparison(eda_df, out_dir),
        plot_outliers(eda_df, out_dir),
    ]
    report = write_summary_report(raw_df, eda_df, saved_paths, REPORTS_DIR / "eda_summary.txt")
    print(report)
    return saved_paths


if __name__ == "__main__":
    run_eda()
