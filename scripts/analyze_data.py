from pathlib import Path

from nb_classification.utils.logging_setup import add_logger
from nb_classification.data_handler.data_preparation import load_raw_data
from nb_classification.settings.settings import DataDirs, TARGET_VARIABLE
from nb_classification.data_handler.plots import save_heatmap_from_csv, plot_save_correlation_heatmap

from nb_classification.data_handler.data_analysis import value_counts_wide, row_percentages, save_csv

logger = add_logger()

logger.info(f"Data analysis for {TARGET_VARIABLE} started.")

raw = load_raw_data()

counts = value_counts_wide(raw, nan_label="NaN")
counts_csv = save_csv(counts, DataDirs.ANALYSIS / f"{TARGET_VARIABLE}_value_counts.csv")

pcts = row_percentages(counts, drop_col="NaN", decimals=2)
pcts_csv = save_csv(pcts, DataDirs.ANALYSIS / f"{TARGET_VARIABLE}_value_pcts.csv")

save_heatmap_from_csv(
    str(pcts_csv), str(DataDirs.FIGURES), f"{TARGET_VARIABLE}_value_pct_plot.png",
    title=f"{TARGET_VARIABLE} Value Distribution Heatmap"
)

plot_save_correlation_heatmap(raw)

logger.info(f"Data analysis for {TARGET_VARIABLE} finished.")
