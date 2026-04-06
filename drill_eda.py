"""Core Skills Drill — Descriptive Analytics

Compute summary statistics, plot distributions, and create a correlation
heatmap for the sample sales dataset.

Usage:
    python drill_eda.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys


def compute_summary(df):
    numeric_df = df.select_dtypes(include="number")

    summary = pd.DataFrame({
        "count": numeric_df.count(),
        "mean": numeric_df.mean(),
        "median": numeric_df.median(),
        "std": numeric_df.std(),
        "min": numeric_df.min(),
        "max": numeric_df.max()
    }).T

    os.makedirs("output", exist_ok=True)
    summary.to_csv("output/summary.csv")

    return summary


def plot_distributions(df, columns, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, col in enumerate(columns):
        sns.histplot(df[col], kde=True, ax=axes[i])
        axes[i].set_title(f"Distribution of {col}")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_correlation(df, output_path):
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr(method="pearson")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()



def main():
    """Load data, compute summary, and generate all plots."""
    os.makedirs("output", exist_ok=True)

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_sales.csv"
    df = pd.read_csv(csv_path)

    compute_summary(df)

    numeric_columns = df.select_dtypes(include="number").columns[:4]
    plot_distributions(df, numeric_columns, "output/distributions.png")

    plot_correlation(df, "output/correlation.png")

if __name__ == "__main__":
    main()