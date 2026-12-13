import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MPL_CACHE = PROJECT_ROOT / ".uv-cache" / "matplotlib"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = PROJECT_ROOT / "archive"
FIGURES_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

# Color palette for ordinal damage_grade (1: Low, 2: Medium, 3: Almost Complete)
GRADE_COLORS = {
    1: "#2E86AB",  # Low damage - steel blue
    2: "#F18F01",  # Medium damage - amber orange
    3: "#C73E1D",  # High/almost complete damage - crimson red
}
GRADE_LABELS = {
    1: "Grade 1 (Thiệt hại thấp)",
    2: "Grade 2 (Thiệt hại trung bình)",
    3: "Grade 3 (Phá hủy gần hoàn toàn)",
}


def set_plot_style() -> None:
    """Configure consistent, publication-ready matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "grid.alpha": 0.35,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def load_raw_data(include_test: bool = True):
    """Load train (merged values + labels) and optionally test dataframe."""
    train_values = pd.read_csv(DATA_DIR / "train_values.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

    assert (train_values["building_id"].values == train_labels["building_id"].values).all(), (
        "building_id alignment mismatch between train_values and train_labels!"
    )
    train_df = train_values.copy()
    train_df["damage_grade"] = train_labels["damage_grade"].values

    if include_test:
        test_df = pd.read_csv(DATA_DIR / "test_values.csv")
        return train_df, test_df
    return train_df
