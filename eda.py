import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_csv(csv_path: str, column_names: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"CSV file not found at '{path}'. "
            "Pass your CSV path as an argument, e.g.: python3 eda.py banknote_authentication.csv"
        )

    if column_names is not None:
        df = pd.read_csv(path, header=None, names=column_names)
    else:
        df = pd.read_csv(path)
    return df


def inspect_dataset(df: pd.DataFrame, target_col: str | None = None) -> None:
    """Print basic dataset structure, info, summary stats, missing values, and duplicates."""
    print("=== First 5 Rows ===")
    print(df.head(), "\n")

    print("=== Dataset Info ===")
    df.info()
    print()

    print("=== Summary Statistics ===")
    print(df.describe().T, "\n")

    print("=== Missing Values per Column ===")
    print(df.isnull().sum(), "\n")

    print(f"=== Duplicate Rows ===\nCount: {df.duplicated().sum()}\n")

    if target_col and target_col in df.columns:
        print(f"=== Class Distribution ({target_col}) ===")
        counts = df[target_col].value_counts(dropna=False)
        ratios = df[target_col].value_counts(normalize=True, dropna=False).round(4)
        print(pd.DataFrame({"count": counts, "ratio": ratios}), "\n")


def handle_missing_by_skewness(
    df: pd.DataFrame,
    target_col: str | None = None,
    skew_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Impute missing values in numeric columns based on skewness:
      - |skew| <= skew_threshold  -> Symmetric       -> fill with MEAN
      - skew > skew_threshold     -> Right-skewed    -> fill with MEDIAN
      - skew < -skew_threshold    -> Left-skewed     -> fill with MEDIAN

    For non-numeric columns, fills missing values with the MODE.
    """
    df_clean = df.copy()
    print("=== Skewness Analysis & Missing Value Handling ===")

    for col in df_clean.columns:
        if col == target_col:
            # Drop rows where the target label itself is missing
            missing_target = df_clean[col].isnull().sum()
            if missing_target > 0:
                df_clean = df_clean.dropna(subset=[col])
                print(f"  [{col}] (target): dropped {missing_target} row(s) with missing labels.")
            continue

        missing_count = int(df_clean[col].isnull().sum())

        if pd.api.types.is_numeric_dtype(df_clean[col]):
            skew_val = float(df_clean[col].skew())

            if skew_val > skew_threshold:
                shape = "Right-skewed"
                strategy = "median"
                fill_value = df_clean[col].median()
            elif skew_val < -skew_threshold:
                shape = "Left-skewed"
                strategy = "median"
                fill_value = df_clean[col].median()
            else:
                shape = "Symmetric"
                strategy = "mean"
                fill_value = df_clean[col].mean()

            if missing_count > 0:
                df_clean[col] = df_clean[col].fillna(fill_value)
                action = f"filled {missing_count} missing with {strategy} ({fill_value:.4f})"
            else:
                action = f"no missing values (would use {strategy} = {fill_value:.4f})"

            print(f"  [{col}] skew={skew_val:+.3f} ({shape:12s}) -> {action}")
        else:
            if missing_count > 0:
                mode_val = df_clean[col].mode(dropna=True)[0]
                df_clean[col] = df_clean[col].fillna(mode_val)
                print(f"  [{col}] categorical -> filled {missing_count} missing with mode ({mode_val})")
            else:
                print(f"  [{col}] categorical -> no missing values")

    print()
    return df_clean


def plot_correlation_heatmap(
    df: pd.DataFrame,
    output_path: str = "correlation_heatmap.png",
) -> None:
    """Plot and save a correlation heatmap for numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
    )
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved heatmap to: {output_path}")
    plt.show()


def plot_kde_distributions(
    df: pd.DataFrame,
    target_col: str | None = None,
    output_path: str = "kde_plots.png",
) -> None:
    """Plot KDE curves for each numeric feature (split by class if target_col is provided)."""
    feature_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col != target_col
    ]

    n_features = len(feature_cols)
    n_cols = 2
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        skew_val = df[col].skew()

        if target_col and target_col in df.columns:
            sns.kdeplot(
                data=df,
                x=col,
                hue=target_col,
                fill=True,
                common_norm=False,
                alpha=0.4,
                ax=ax,
            )
        else:
            sns.kdeplot(data=df, x=col, fill=True, alpha=0.4, ax=ax)

        ax.set_title(f"{col} (skew = {skew_val:+.2f})")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")

    # Hide unused subplot panels if odd number of features
    for j in range(n_features, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("KDE Distributions of Features", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved KDE plots to: {output_path}")
    plt.show()


if __name__ == "__main__":
    # Default to a Banknote Authentication CSV in this folder, or pass any CSV via CLI:
    #   python3 eda.py path/to/your_dataset.csv [target_column_name]
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "banknote_authentication.csv"
    target_column = sys.argv[2] if len(sys.argv) > 2 else "class"

    # Note: If your UCI Banknote file has NO header row, pass:
    # column_names=["variance", "skewness", "curtosis", "entropy", "class"]
    df = load_csv(csv_file)

    inspect_dataset(df, target_col=target_column)
    df_clean = handle_missing_by_skewness(df, target_col=target_column, skew_threshold=0.5)

    plot_correlation_heatmap(df_clean)
    plot_kde_distributions(df_clean, target_col=target_column)
