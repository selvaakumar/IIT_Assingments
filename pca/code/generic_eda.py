"""
generic_eda.py - reusable EDA helpers for any tabular pandas dataset.

Install:
    pip install pandas numpy matplotlib seaborn

Usage:
    import pandas as pd
    from generic_eda import EDA

    df = pd.read_csv("data.csv")
    eda = EDA(df, output_dir="eda_outputs")

    eda.overview()
    eda.missing_values()
    eda.duplicates()
    eda.summary_statistics()
    eda.plot_numeric_distributions()
    eda.plot_categorical_distributions()
    eda.plot_boxplots()
    eda.plot_correlation()
    eda.highly_correlated_features(0.80)

    # Optional: pass the target column explicitly
    eda.plot_target_distribution("target")
    eda.plot_numeric_vs_target("target")
    eda.plot_categorical_vs_target("target")
    eda.plot_scatter("numeric_x", "numeric_y", hue="target")

No domain-specific columns or target names are assumed.
"""

from pathlib import Path
import math
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class EDA:
    """General-purpose exploratory data analysis for pandas DataFrames."""

    def __init__(
        self,
        data: pd.DataFrame,
        id_columns: Optional[Sequence[str]] = None,
        output_dir: Optional[str] = None,
        random_state: int = 42,
        style: str = "whitegrid",
    ):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if data.empty:
            raise ValueError("The DataFrame is empty.")

        self.df = data.copy()
        self.id_columns = list(id_columns or [])
        self.random_state = random_state
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style=style)

    @property
    def numeric_columns(self):
        return [
            c for c in self.df.select_dtypes(include=np.number).columns
            if c not in self.id_columns
        ]

    @property
    def categorical_columns(self):
        return [
            c for c in self.df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns if c not in self.id_columns
        ]

    def _check(self, column):
        if column not in self.df.columns:
            raise KeyError(f"'{column}' not found. Available: {self.df.columns.tolist()}")

    def _columns(self, columns, defaults):
        result = list(columns) if columns is not None else list(defaults)
        for col in result:
            self._check(col)
        return result

    def _finish(self, filename=None, show=True):
        plt.tight_layout()
        if filename and self.output_dir:
            path = self.output_dir / filename
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Saved: {path}")
        if show:
            plt.show()
        else:
            plt.close()

    def overview(self):
        """Print shape, memory use, dtypes, and detected column groups."""
        print(f"Rows: {len(self.df):,}")
        print(f"Columns: {self.df.shape[1]:,}")
        print(f"Memory: {self.df.memory_usage(deep=True).sum()/1024**2:.2f} MB")
        print("\\nData types:\\n", self.df.dtypes)
        print("\\nNumeric columns:", self.numeric_columns)
        print("Categorical columns:", self.categorical_columns)

    def missing_values(self, plot=True, show=True):
        """Return missing-value counts and percentages."""
        result = pd.DataFrame({
            "missing_count": self.df.isna().sum(),
            "missing_percent": self.df.isna().mean() * 100,
        }).sort_values("missing_percent", ascending=False)
        missing = result[result.missing_count > 0]
        print(missing if not missing.empty else "No missing values found.")
        if plot and not missing.empty:
            plt.figure(figsize=(10, max(4, len(missing) * 0.35)))
            plot_data = missing.reset_index(names="column")
            sns.barplot(data=plot_data, x="missing_percent", y="column")
            plt.title("Missing Values by Column")
            self._finish("missing_values.png", show)
        return result

    def duplicates(self):
        """Return the number of duplicated rows."""
        count = int(self.df.duplicated().sum())
        print(f"Duplicate rows: {count:,} ({count / len(self.df) * 100:.2f}%)")
        return count

    def summary_statistics(self):
        """Return descriptive statistics for numeric and categorical columns."""
        numeric = self.df[self.numeric_columns].describe().T
        categorical = self.df[self.categorical_columns].describe().T
        print("Numeric summary:\\n", numeric)
        print("\\nCategorical summary:\\n", categorical)
        return numeric, categorical

    def value_counts(self, column, normalize=False):
        """Show category/value frequencies for any selected column."""
        self._check(column)
        result = self.df[column].value_counts(dropna=False, normalize=normalize)
        print(result)
        return result

    def plot_target_distribution(self, target, show=True):
        """Plot the distribution of a target/label column supplied by the user."""
        self._check(target)
        counts = self.df[target].value_counts(dropna=False)
        plt.figure(figsize=(8, 5))
        plot_data = counts.rename_axis(target).reset_index(name="count")
        sns.barplot(data=plot_data, x=target, y="count")
        plt.title(f"Distribution of {target}")
        plt.xticks(rotation=30)
        self._finish("target_distribution.png", show)
        return counts

    def plot_numeric_distributions(self, columns=None, bins=30, show=True):
        """Plot histograms with KDE for numeric columns."""
        selected = self._columns(columns, self.numeric_columns)
        if not selected:
            print("No numeric columns found.")
            return
        ncols = 3
        fig, axes = plt.subplots(
            math.ceil(len(selected)/ncols), ncols,
            figsize=(5*ncols, 4*math.ceil(len(selected)/ncols)),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                raise TypeError(f"{col} is not numeric.")
            sns.histplot(self.df[col].dropna(), bins=bins, kde=True, ax=ax)
            ax.set_title(f"Distribution: {col}")
        for ax in axes.flat[len(selected):]:
            ax.remove()
        self._finish("numeric_distributions.png", show)

    def plot_categorical_distributions(self, columns=None, top_n=20, show=True):
        """Plot value counts for categorical columns (top_n categories per plot)."""
        selected = self._columns(columns, self.categorical_columns)
        if not selected:
            print("No categorical columns found.")
            return
        ncols = 2
        fig, axes = plt.subplots(
            math.ceil(len(selected)/ncols), ncols,
            figsize=(14, 4.5*math.ceil(len(selected)/ncols)),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            counts = self.df[col].fillna("Missing").astype(str).value_counts()
            if top_n is not None:
                counts = counts.head(top_n)
            sns.barplot(x=counts.values, y=counts.index, ax=ax)
            ax.set_title(f"Category counts: {col}")
            ax.set_xlabel("Count")
        for ax in axes.flat[len(selected):]:
            ax.remove()
        self._finish("categorical_distributions.png", show)

    def plot_boxplots(self, columns=None, show=True):
        """Plot numeric boxplots to inspect spread and possible outliers."""
        selected = self._columns(columns, self.numeric_columns)
        if not selected:
            print("No numeric columns found.")
            return
        ncols = 3
        fig, axes = plt.subplots(
            math.ceil(len(selected)/ncols), ncols,
            figsize=(15, 4*math.ceil(len(selected)/ncols)),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                raise TypeError(f"{col} is not numeric.")
            sns.boxplot(y=self.df[col], ax=ax)
            ax.set_title(col)
        for ax in axes.flat[len(selected):]:
            ax.remove()
        self._finish("boxplots.png", show)

    def correlation_matrix(self, method="pearson"):
        """Return numeric-column correlation matrix."""
        return self.df[self.numeric_columns].corr(method=method)

    def highly_correlated_features(self, threshold=0.80, method="pearson"):
        """Return unique feature pairs with absolute correlation >= threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        corr = self.correlation_matrix(method)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = upper.stack().rename("correlation").reset_index()
        pairs.columns = ["feature_1", "feature_2", "correlation"]
        if pairs.empty:
            print("No feature pairs available.")
            return pairs
        pairs["absolute_correlation"] = pairs.correlation.abs()
        result = pairs[pairs.absolute_correlation >= threshold].sort_values(
            "absolute_correlation", ascending=False
        )
        print(result)
        return result

    def plot_correlation(self, method="pearson", annot=True, show=True):
        """Plot and return a correlation heatmap."""
        corr = self.correlation_matrix(method)
        if corr.empty:
            print("No numeric columns available.")
            return corr
        size = max(7, min(18, len(corr.columns) * 0.8))
        plt.figure(figsize=(size, size * 0.75))
        sns.heatmap(corr, annot=annot, fmt=".2f", cmap="coolwarm", center=0)
        plt.title(f"Correlation Heatmap ({method})")
        self._finish("correlation_heatmap.png", show)
        return corr

    def plot_numeric_vs_target(self, target, columns=None, kind="box", show=True):
        """Compare numeric features across classes/groups of a supplied target."""
        self._check(target)
        if kind not in {"box", "violin"}:
            raise ValueError("kind must be 'box' or 'violin'.")
        selected = self._columns(columns, self.numeric_columns)
        if not selected:
            print("No numeric columns found.")
            return
        ncols = 2
        fig, axes = plt.subplots(
            math.ceil(len(selected)/ncols), ncols,
            figsize=(14, 4.5*math.ceil(len(selected)/ncols)),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                raise TypeError(f"{col} is not numeric.")
            plotter = sns.boxplot if kind == "box" else sns.violinplot
            plotter(data=self.df, x=target, y=col, ax=ax)
            ax.set_title(f"{col} by {target}")
            ax.tick_params(axis="x", rotation=25)
        for ax in axes.flat[len(selected):]:
            ax.remove()
        self._finish(f"numeric_vs_target_{kind}.png", show)

    def plot_categorical_vs_target(
        self, target, columns=None, normalize=True, show=True
    ):
        """Compare target composition across selected categorical columns."""
        self._check(target)
        selected = self._columns(columns, self.categorical_columns)
        if not selected:
            print("No categorical columns found.")
            return
        ncols = 2
        fig, axes = plt.subplots(
            math.ceil(len(selected)/ncols), ncols,
            figsize=(14, 5*math.ceil(len(selected)/ncols)),
            squeeze=False,
        )
        for ax, col in zip(axes.flat, selected):
            table = pd.crosstab(
                self.df[col].fillna("Missing"),
                self.df[target].fillna("Missing"),
                normalize="index" if normalize else False,
            )
            table.plot(kind="bar", stacked=True, ax=ax)
            ax.set_title(f"{target} by {col}")
            ax.set_ylabel("Proportion" if normalize else "Count")
            ax.tick_params(axis="x", rotation=30)
            if normalize:
                ax.set_ylim(0, 1)
        for ax in axes.flat[len(selected):]:
            ax.remove()
        self._finish("categorical_vs_target.png", show)

    def plot_scatter(self, x, y, hue=None, sample_size=10000, show=True):
        """Plot two numeric columns; optionally color points by a third column."""
        self._check(x)
        self._check(y)
        if hue:
            self._check(hue)
        if not pd.api.types.is_numeric_dtype(self.df[x]):
            raise TypeError(f"{x} must be numeric.")
        if not pd.api.types.is_numeric_dtype(self.df[y]):
            raise TypeError(f"{y} must be numeric.")
        cols = [x, y] + ([hue] if hue else [])
        plot_data = self.df[cols].dropna()
        if sample_size is not None and len(plot_data) > sample_size:
            plot_data = plot_data.sample(sample_size, random_state=self.random_state)
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=plot_data, x=x, y=y, hue=hue, alpha=0.6)
        plt.title(f"{x} vs {y}")
        self._finish(f"scatter_{x}_vs_{y}.png", show)

    def save_report(self, filename="eda_report.txt"):
        """Save general dataset diagnostics to a text file."""
        if self.output_dir is None:
            raise ValueError("Set output_dir in EDA(...) to save a report.")
        path = self.output_dir / filename
        with path.open("w", encoding="utf-8") as f:
            f.write("EDA REPORT\\n" + "="*60 + "\\n")
            f.write(f"Shape: {self.df.shape}\\n")
            f.write(f"Duplicate rows: {self.df.duplicated().sum()}\\n\\n")
            f.write("DATA TYPES\\n" + self.df.dtypes.to_string())
            f.write("\\n\\nMISSING VALUES\\n" + self.df.isna().sum().to_string())
            f.write("\\n\\nNUMERICAL SUMMARY\\n")
            f.write(self.df[self.numeric_columns].describe().to_string())
            f.write("\\n\\nCATEGORICAL SUMMARY\\n")
            f.write(self.df[self.categorical_columns].describe().to_string())
        print(f"Report saved to: {path}")
        return path
