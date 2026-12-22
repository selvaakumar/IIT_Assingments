"""
Reusable EDA utilities for manufacturing quality datasets.

Expected example columns:
    Batch_ID, Machine_ID, Shift, Operator_Experience,
    Material_Hardness, Material_Thickness, Machine_Temperature,
    Coolant_Temperature, Vibration_Level, Cutting_Speed,
    Feed_Rate, Spindle_Speed, Tool_Wear, Humidity,
    Defect_Type, Quality_Status

Install dependencies:
    pip install pandas numpy matplotlib seaborn

Quick start:
    import pandas as pd
    from manufacturing_eda import ManufacturingEDA

    df = pd.read_csv("manufacturing_quality.csv")
    eda = ManufacturingEDA(df, target="Quality_Status")

    eda.dataset_overview()
    eda.missing_values()
    eda.target_distribution()
    eda.plot_numeric_distributions()
    eda.plot_numeric_boxplots()
    eda.plot_correlation_heatmap()
    eda.plot_numeric_features_by_target()
    eda.plot_categorical_features_by_target()
    eda.plot_machine_quality()
    eda.plot_scatter("Machine_Temperature", "Vibration_Level")

Notes:
- These functions are for exploration, not model training.
- Remove post-outcome fields (for example, Defect_Type if assigned after
  inspection) from model inputs to avoid target leakage.
- Correlation is a measure of association, not causation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class ManufacturingEDA:
    """A small reusable EDA helper for manufacturing quality datasets."""

    def __init__(
        self,
        data: pd.DataFrame,
        target: str = "Quality_Status",
        id_columns: Optional[Sequence[str]] = None,
        output_dir: Optional[str] = None,
        style: str = "whitegrid",
    ) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if data.empty:
            raise ValueError("data is empty.")

        self.df = data.copy()
        self.target = target
        self.id_columns = list(id_columns or ["Batch_ID"])
        self.output_dir = Path(output_dir) if output_dir else None

        sns.set_theme(style=style)

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def numeric_columns(self) -> list[str]:
        """Numeric columns, excluding configured ID columns."""
        return [
            col for col in self.df.select_dtypes(include=np.number).columns
            if col not in self.id_columns
        ]

    @property
    def categorical_columns(self) -> list[str]:
        """Categorical columns, excluding the target and configured IDs."""
        return [
            col for col in self.df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns
            if col not in self.id_columns and col != self.target
        ]

    def _check_column(self, column: str) -> None:
        if column not in self.df.columns:
            raise KeyError(
                f"Column '{column}' not found. Available columns: "
                f"{list(self.df.columns)}"
            )

    def _finish_plot(
        self,
        filename: Optional[str] = None,
        show: bool = True,
        tight_layout: bool = True,
    ) -> None:
        if tight_layout:
            plt.tight_layout()

        if filename and self.output_dir:
            path = self.output_dir / filename
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Saved: {path}")

        if show:
            plt.show()
        else:
            plt.close()

    def dataset_overview(self) -> None:
        """Print dataset shape, data types, memory usage and descriptive stats."""
        print("=" * 65)
        print("DATASET OVERVIEW")
        print("=" * 65)
        print(f"Rows: {self.df.shape[0]:,}")
        print(f"Columns: {self.df.shape[1]:,}")
        print(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        print("\nDATA TYPES")
        print(self.df.dtypes)

        print("\nNUMERICAL SUMMARY")
        if self.numeric_columns:
            print(self.df[self.numeric_columns].describe().T)
        else:
            print("No numeric columns found.")

        print("\nCATEGORICAL SUMMARY")
        cat_cols = self.df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        if cat_cols:
            print(self.df[cat_cols].describe().T)
        else:
            print("No categorical columns found.")

    def missing_values(self, plot: bool = True, show: bool = True) -> pd.DataFrame:
        """Return missing-value counts and percentages; optionally plot them."""
        result = pd.DataFrame({
            "missing_count": self.df.isna().sum(),
            "missing_percent": self.df.isna().mean().mul(100),
        }).sort_values("missing_percent", ascending=False)

        print(result[result["missing_count"] > 0])
        if not (result["missing_count"] > 0).any():
            print("No missing values found.")

        if plot:
            missing = result[result["missing_count"] > 0]
            if not missing.empty:
                plt.figure(figsize=(10, max(4, len(missing) * 0.35)))
                sns.barplot(
                    x="missing_percent",
                    y=missing.index,
                    data=missing,
                )
                plt.xlabel("Missing values (%)")
                plt.ylabel("Column")
                plt.title("Missing Values by Column")
                self._finish_plot("missing_values.png", show)
        return result

    def duplicate_summary(self) -> int:
        """Print and return the number of duplicate rows."""
        count = int(self.df.duplicated().sum())
        percentage = count / len(self.df) * 100
        print(f"Duplicate rows: {count:,} ({percentage:.2f}%)")
        return count

    def target_distribution(
        self,
        target: Optional[str] = None,
        show: bool = True,
        normalize: bool = False,
    ) -> pd.Series:
        """Show class counts or proportions for the target column."""
        column = target or self.target
        self._check_column(column)

        counts = self.df[column].value_counts(
            dropna=False, normalize=normalize
        )
        print(counts)

        plt.figure(figsize=(8, 5))
        plot_data = counts.rename_axis(column).reset_index(name="value")
        sns.barplot(data=plot_data, x=column, y="value")
        plt.title(f"{column} Distribution")
        plt.xlabel(column)
        plt.ylabel("Proportion" if normalize else "Count")
        self._finish_plot("target_distribution.png", show)
        return counts

    def plot_numeric_distributions(
        self,
        columns: Optional[Sequence[str]] = None,
        bins: int = 30,
        columns_per_row: int = 3,
        show: bool = True,
    ) -> None:
        """Plot histograms for numeric features."""
        selected = list(columns) if columns is not None else self.numeric_columns
        if not selected:
            print("No numeric columns to plot.")
            return

        for col in selected:
            self._check_column(col)
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                raise TypeError(f"'{col}' is not numeric.")

        nrows = math.ceil(len(selected) / columns_per_row)
        fig, axes = plt.subplots(
            nrows, columns_per_row,
            figsize=(5 * columns_per_row, 3.8 * nrows),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            sns.histplot(
                self.df[col].dropna(),
                bins=bins,
                kde=True,
                ax=ax,
            )
            ax.set_title(f"Distribution: {col}")
        for ax in axes.flat[len(selected):]:
            ax.remove()

        self._finish_plot("numeric_distributions.png", show)

    def plot_numeric_boxplots(
        self,
        columns: Optional[Sequence[str]] = None,
        show: bool = True,
    ) -> None:
        """Plot numeric feature boxplots, one feature per panel."""
        selected = list(columns) if columns is not None else self.numeric_columns
        if not selected:
            print("No numeric columns to plot.")
            return

        ncols = 3
        nrows = math.ceil(len(selected) / ncols)
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(5 * ncols, 4 * nrows),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            self._check_column(col)
            sns.boxplot(y=self.df[col], ax=ax)
            ax.set_title(col)
            ax.set_xlabel("")
        for ax in axes.flat[len(selected):]:
            ax.remove()

        self._finish_plot("numeric_boxplots.png", show)

    def correlation_matrix(
        self,
        method: str = "pearson",
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Return numeric correlations; optionally return strong pairs only.

        threshold is an absolute correlation threshold, e.g. 0.70.
        """
        corr = self.df[self.numeric_columns].corr(method=method)
        if threshold is None:
            return corr

        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")

        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = (
            upper.stack()
            .rename("correlation")
            .reset_index()
            .rename(columns={"level_0": "feature_1", "level_1": "feature_2"})
        )
        pairs["absolute_correlation"] = pairs["correlation"].abs()
        return pairs[pairs["absolute_correlation"] >= threshold].sort_values(
            "absolute_correlation", ascending=False
        )

    def plot_correlation_heatmap(
        self,
        method: str = "pearson",
        annot: bool = True,
        show: bool = True,
    ) -> pd.DataFrame:
        """Plot and return the numeric-feature correlation matrix."""
        corr = self.correlation_matrix(method=method)
        if corr.empty:
            print("No numeric columns available for correlation.")
            return corr

        size = max(8, min(18, len(corr.columns) * 0.8))
        plt.figure(figsize=(size, size * 0.75))
        sns.heatmap(
            corr,
            annot=annot,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=0.3,
        )
        plt.title(f"Feature Correlation Heatmap ({method})")
        self._finish_plot("correlation_heatmap.png", show)
        return corr

    def plot_numeric_features_by_target(
        self,
        target: Optional[str] = None,
        columns: Optional[Sequence[str]] = None,
        kind: str = "box",
        show: bool = True,
    ) -> None:
        """Compare each numeric feature across target classes.

        kind can be 'box' or 'violin'.
        """
        target_col = target or self.target
        self._check_column(target_col)
        selected = list(columns) if columns is not None else self.numeric_columns
        if kind not in {"box", "violin"}:
            raise ValueError("kind must be either 'box' or 'violin'.")
        if not selected:
            print("No numeric columns to compare.")
            return

        ncols = 2
        nrows = math.ceil(len(selected) / ncols)
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(7 * ncols, 4.5 * nrows),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            self._check_column(col)
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                raise TypeError(f"'{col}' is not numeric.")
            if kind == "box":
                sns.boxplot(data=self.df, x=target_col, y=col, ax=ax)
            else:
                sns.violinplot(data=self.df, x=target_col, y=col, ax=ax)
            ax.set_title(f"{col} by {target_col}")
            ax.tick_params(axis="x", rotation=20)
        for ax in axes.flat[len(selected):]:
            ax.remove()

        self._finish_plot(f"numeric_features_by_target_{kind}.png", show)

    def plot_categorical_features_by_target(
        self,
        target: Optional[str] = None,
        columns: Optional[Sequence[str]] = None,
        normalize: bool = True,
        show: bool = True,
    ) -> None:
        """Compare target composition across categorical features.

        Uses within-category proportions by default, making categories with
        different sample counts easier to compare.
        """
        target_col = target or self.target
        self._check_column(target_col)
        selected = list(columns) if columns is not None else self.categorical_columns
        if not selected:
            print("No categorical columns to compare.")
            return

        ncols = 2
        nrows = math.ceil(len(selected) / ncols)
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(8 * ncols, 4.8 * nrows),
            squeeze=False,
        )

        for ax, col in zip(axes.flat, selected):
            self._check_column(col)
            table = pd.crosstab(
                self.df[col].fillna("Missing"),
                self.df[target_col].fillna("Missing"),
                normalize="index" if normalize else False,
            )
            table.plot(kind="bar", stacked=True, ax=ax)
            ax.set_title(f"{target_col} by {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Proportion" if normalize else "Count")
            ax.tick_params(axis="x", rotation=30)
            if normalize:
                ax.set_ylim(0, 1)
        for ax in axes.flat[len(selected):]:
            ax.remove()

        self._finish_plot("categorical_features_by_target.png", show)

    def plot_machine_quality(
        self,
        machine_col: str = "Machine_ID",
        target: Optional[str] = None,
        normalize: bool = True,
        show: bool = True,
    ) -> pd.DataFrame:
        """Compare quality outcomes across machines and return the crosstab."""
        target_col = target or self.target
        self._check_column(machine_col)
        self._check_column(target_col)

        table = pd.crosstab(
            self.df[machine_col].fillna("Missing"),
            self.df[target_col].fillna("Missing"),
            normalize="index" if normalize else False,
        )
        print(table)

        ax = table.plot(
            kind="bar",
            stacked=True,
            figsize=(10, 5),
        )
        ax.set_title(f"{target_col} by {machine_col}")
        ax.set_xlabel(machine_col)
        ax.set_ylabel("Proportion" if normalize else "Count")
        ax.tick_params(axis="x", rotation=0)
        if normalize:
            ax.set_ylim(0, 1)
        self._finish_plot("machine_quality_comparison.png", show)
        return table

    def plot_scatter(
        self,
        x: str,
        y: str,
        hue: Optional[str] = None,
        sample_size: Optional[int] = 10000,
        show: bool = True,
    ) -> None:
        """Plot two numeric features; sample large datasets for readability."""
        self._check_column(x)
        self._check_column(y)
        if hue:
            self._check_column(hue)

        plot_df = self.df[[x, y] + ([hue] if hue else [])].dropna()
        if sample_size and len(plot_df) > sample_size:
            plot_df = plot_df.sample(sample_size, random_state=42)

        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=plot_df, x=x, y=y, hue=hue, alpha=0.6)
        plt.title(f"{x} vs {y}")
        self._finish_plot(f"scatter_{x}_vs_{y}.png", show)

    def save_summary(self, filename: str = "eda_summary.txt") -> Path:
        """Save a compact text summary when output_dir was configured."""
        if self.output_dir is None:
            raise ValueError(
                "Set output_dir when creating ManufacturingEDA to save files."
            )

        path = self.output_dir / filename
        with path.open("w", encoding="utf-8") as file:
            file.write(f"Rows: {len(self.df):,}\n")
            file.write(f"Columns: {self.df.shape[1]:,}\n\n")
            file.write("Column data types:\n")
            file.write(self.df.dtypes.to_string())
            file.write("\n\nMissing values:\n")
            file.write(self.df.isna().sum().to_string())
            file.write(f"\n\nDuplicate rows: {self.df.duplicated().sum()}\n")
            file.write("\nNumeric summary:\n")
            file.write(self.df[self.numeric_columns].describe().to_string())
            if self.target in self.df.columns:
                file.write(f"\n\nTarget distribution ({self.target}):\n")
                file.write(self.df[self.target].value_counts(dropna=False).to_string())

        print(f"Saved: {path}")
        return path


if __name__ == "__main__":
    # Example command-line-style test with synthetic data.
    demo = pd.DataFrame({
        "Batch_ID": range(1, 101),
        "Machine_ID": np.random.choice(["M1", "M2", "M3"], 100),
        "Shift": np.random.choice(["Morning", "Evening", "Night"], 100),
        "Machine_Temperature": np.random.normal(180, 10, 100),
        "Vibration_Level": np.random.normal(2.5, 0.5, 100),
        "Tool_Wear": np.random.uniform(0, 100, 100),
        "Quality_Status": np.random.choice(["Passed", "Failed"], 100),
    })

    eda = ManufacturingEDA(
        demo,
        target="Quality_Status",
        output_dir="eda_outputs",
    )
    eda.dataset_overview()
    eda.missing_values()
    eda.duplicate_summary()
    eda.target_distribution()
    eda.plot_numeric_distributions()
    eda.plot_numeric_boxplots()
    eda.plot_correlation_heatmap()
    eda.plot_numeric_features_by_target()
    eda.plot_categorical_features_by_target()
    eda.plot_machine_quality()
    eda.plot_scatter(
        "Machine_Temperature",
        "Vibration_Level",
        hue="Quality_Status",
    )
    eda.save_summary()
