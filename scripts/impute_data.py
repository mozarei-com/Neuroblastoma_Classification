import numpy as np
import pandas as pd
from nb_classification.imputation.mice_imputer import MICEImputer

from nb_classification.utils.logging_setup import add_logger
from nb_classification.data_handler.data_preparation import load_raw_data, split_data
from nb_classification.settings.settings import BASE_DATA_DIR, TARGET_VARIABLE

logger = add_logger()

raw_data = load_raw_data()
X = raw_data.copy()

nominal_vars = ['Primary Tumor Site', 'Stage', 'Metastasis Site', 'Surgical Margin']
ordinal_vars = ['Age', 'Extent of Tumor Resection', 'Differentiation', 'Tumor Size', 'COG']
imputation_methods = [
    'rf' if col in nominal_vars
    else 'rf' if col in ordinal_vars
    else 'rf'
    for col in X.columns
]



imp = MICEImputer(methods=imputation_methods, max_iter=8, random_state=7, k_pmm=5, verbose=1)
X_imp = imp.fit_transform(X)

# ---- Checks ----
assert not np.isnan(X_imp.values).any(), "Imputed data still contains NaNs!"

logger.info("Data Imputation Completed.")