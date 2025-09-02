from pathlib import Path
import warnings
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from typing import List
from nb_classification.utils.file_utils import ensure_dir
from nb_classification.settings.settings import TARGET_VARIABLE, NOMINAL_VARS, DataDirs

def read_value_pct_csv(csv_path):
    df = pd.read_csv(csv_path, index_col=0).apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any(): warnings.warn("NaNs found; shown as blank tiles.")
    if df.min().min() < 0 or df.max().max() > 100:
        warnings.warn("Values outside [0,100]; clipping."); df = df.clip(0, 100)
    return df

def plot_value_pct_heatmap(df, out_path, *, title=None, cmap="turbo", gamma=0.6, show_labels=True):
    out_path = Path(out_path); ensure_dir(out_path.parent)
    sns.set_theme(style="white")
    h = max(4, min(30, df.shape[0]*0.35)); w = max(6, min(20, df.shape[1]*0.6))
    fig, ax = plt.subplots(figsize=(w, h))
    if show_labels:
        fmt = lambda x: "" if pd.isna(x) or int(round(float(x))) == 0 else f"{int(round(float(x)))}%"
        labels = df.map(fmt) if hasattr(pd.DataFrame, "map") else df.applymap(fmt)
    else: labels = False
    norm = PowerNorm(gamma=gamma, vmin=0, vmax=100) if gamma else None
    sns.heatmap(df, ax=ax, cmap=cmap, norm=norm, vmin=None if gamma else 0, vmax=None if gamma else 100,
                annot=labels, fmt="", annot_kws={"fontsize":8},
                cbar_kws={"label": "Percentage (%)"}, linewidths=0.5, linecolor="white")
    ax.set_xlabel("Class"); ax.set_ylabel("Feature")
    if title: ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=45)
    for t in ax.get_xticklabels(): t.set_horizontalalignment("right"); t.set_rotation_mode("anchor")
    fig.tight_layout(); fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return out_path

def save_heatmap_from_csv(csv_path, out_dir="artifacts", filename=None, **kwargs):
    csv_path = Path(csv_path); filename = filename or f"{csv_path.stem}_heatmap.png"
    return plot_value_pct_heatmap(read_value_pct_csv(csv_path), Path(out_dir)/filename, **kwargs)

def plot_save_correlation_heatmap(input_data: pd.DataFrame, nominal_vars: List = None,
                                  target_variable: str = None):
    if not nominal_vars:
        nominal_vars = NOMINAL_VARS
    target_variable = target_variable or TARGET_VARIABLE
    plot_data = input_data.copy().drop(columns = nominal_vars)
    plot_name = f"{target_variable}_Correlation_Heatmap"

    plt.figure(figsize=(15, 8))
    sns.heatmap(plot_data.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title(plot_name)
    plt.savefig(DataDirs.FIGURES / f"{plot_name}.png", dpi=300, bbox_inches='tight')