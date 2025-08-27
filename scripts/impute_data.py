import numpy as np
import pandas as pd
from pathlib import Path

from nb_classification.utils.logging_setup import add_logger
from nb_classification.data_handler.data_preparation import load_raw_data, split_data
from nb_classification.settings.settings import BASE_DATA_DIR, TARGET_VARIABLE, RANDOM_STATE

from nb_classification.imputation.imputation_engine import ImputationEngine, EvalConfig
from nb_classification.imputation.mice_imputer import MICEImputer
from nb_classification.utils.file_utils import ensure_dir


logger = add_logger()


def main():
    raw_data = load_raw_data()
    df = raw_data.copy()
    IMPUTATION_DIR = BASE_DATA_DIR + f'/imputation/{TARGET_VARIABLE}'
    ensure_dir(IMPUTATION_DIR)

    imputation_methods = ['mice', 'knn']

    nominal_vars = ['Primary Tumor Site', 'Stage', 'Metastasis Site', 'Surgical Margin']
    ordinal_vars = ['Age', 'Extent of Tumor Resection', 'Differentiation', 'Tumor Size', 'COG']
    var_types = [
        'nominal' if col in nominal_vars
        else 'ordinal' if col in ordinal_vars
        else 'binary'
        for col in df.columns
    ]

    outdir = Path(IMPUTATION_DIR); outdir.mkdir(exist_ok=True)
    engine = ImputationEngine(df, var_types, output_dir=outdir, random_state=RANDOM_STATE)

    cfg = EvalConfig(n_iter=10, missing_rate=0.05, mechanism="mcar", random_state=RANDOM_STATE)
    results = engine.evaluate_imputers(methods=("gower_knn","mice"), cfg=cfg, save_csv=True,
                                        filename = f'{TARGET_VARIABLE}_imputation_eval.csv')
    print("Evaluation results:\n", results.head())

    best, row = engine.best_imputer(metric="gower_mean", larger_is_better=False)
    print("Best imputer:", best)

    X_train, X_test, y_train, y_test = split_data(df)
    train = pd.concat([X_train, y_train], axis = 1)
    data_sets = {'train': train , 'total': df}

    for set_name, set_data in data_sets.items():
        engine = ImputationEngine(set_data, var_types, output_dir=outdir, random_state=RANDOM_STATE)
        for method in imputation_methods:
            imputed = engine.impute(method, save_csv=True, \
                                    filename=f"{TARGET_VARIABLE}_{set_name}_imputed_{method}.csv")
            assert not np.isnan(imputed.values).any()
            logger.info(f"Imputed Dataset saved for data set: {set_name} with method: {method}")

if __name__ == "__main__":
    main()