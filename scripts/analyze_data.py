from pathlib import Path

from nb_classification.utils.logging_setup import add_logger
from nb_classification.data_handler.data_preparation import load_raw_data
from nb_classification.settings.settings import BASE_DATA_DIR, TARGET_VARIABLE
from nb_classification.data_handler.value_pct_heatmap import save_heatmap_from_csv

from nb_classification.data_handler.data_analysis import value_counts_wide, row_percentages, save_csv

logger = add_logger()

ANALYSIS_DIR = Path(BASE_DATA_DIR) / "analysis"
FIGURE_DIR = Path(BASE_DATA_DIR) / "figures" / TARGET_VARIABLE

raw = load_raw_data()

counts = value_counts_wide(raw, nan_label="NaN")
counts_csv = save_csv(counts, ANALYSIS_DIR / f"{TARGET_VARIABLE}_value_counts.csv")

pcts = row_percentages(counts, drop_col="NaN", decimals=2)
pcts_csv = save_csv(pcts, ANALYSIS_DIR / f"{TARGET_VARIABLE}_value_pcts.csv")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
save_heatmap_from_csv(
    str(pcts_csv), str(FIGURE_DIR), f"{TARGET_VARIABLE}_value_pct_plot.png",
    title=f"{TARGET_VARIABLE} Value Distribution Heatmap"
)

logger.info("Data Analysis Completed.")
