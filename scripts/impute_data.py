import numpy as np
import pandas as pd
from pathlib import Path

from nb_classification.utils.logging_setup import add_logger
from nb_classification.data_handler.data_preparation import load_raw_data, split_data
from nb_classification.settings.settings import BASE_DATA_DIR, TARGET_VARIABLE, RANDOM_STATE

from nb_classification.imputation.imputation_engine import ImputationEngine, EvalConfig
from nb_classification.utils.file_utils import ensure_dir


logger = add_logger()


def main():
    imputation_methods = ['MICE', 'KNN']
    raw_data = load_raw_data()
    df = raw_data.copy()
    data = df.copy()

    # Special Indices
    if TARGET_VARIABLE == 'Survival Status':
        special_indices = [23, 90, 93, 119, 121, 123, 124, 133, 135, 147, 153, 157, 159]
        data.loc[special_indices, TARGET_VARIABLE] = np.nan

    missing_rate = round(data.isna().sum().sum() / (data.shape[0] * data.shape[1]), 4)
    logger.info(f"Starting imputation workflow - Original data missing rate: {missing_rate}")

    IMPUTATION_DIR = BASE_DATA_DIR + f'/imputation/{TARGET_VARIABLE}'
    ensure_dir(IMPUTATION_DIR)

    nominal_vars = ['Primary Tumor Site', 'Stage', 'Metastasis Site', 'Surgical Margin']
    ordinal_vars = ['Age', 'Extent of Tumor Resection', 'Differentiation', 'Tumor Size', 'COG']
    var_types = [
        'nominal' if col in nominal_vars
        else 'ordinal' if col in ordinal_vars
        else 'binary'
        for col in data.columns
    ]

    outdir = Path(IMPUTATION_DIR); outdir.mkdir(exist_ok=True)
    engine = ImputationEngine(data, var_types, output_dir=outdir, random_state=RANDOM_STATE)

    cfg = EvalConfig(n_iter=10, missing_rate=0.1, mechanism="mcar", random_state=RANDOM_STATE)
    results = engine.evaluate_imputers(methods=imputation_methods, cfg=cfg, save_csv=True,
                                        filename = f'{TARGET_VARIABLE}_imputation_eval.csv')
    print("Evaluation results:\n", results.head())

    best, row = engine.best_imputer(metric="gower_mean", larger_is_better=False)
    print("Best imputer:", best)

    X_train, X_test, y_train, y_test = split_data(df)
    train = pd.concat([X_train, y_train], axis = 1)

    # The imputed dataset for test is the whole dataset
    # The test dataset will be extracted from it later
    data_sets = {'train': train, 'test': df}

    for set_name, set_data in data_sets.items():
        engine = ImputationEngine(set_data, var_types, output_dir=outdir, random_state=RANDOM_STATE)
        for method in imputation_methods:
            imputed = engine.impute(method, save_csv=True, \
                                    filename=f"{TARGET_VARIABLE}_{set_name}_imputed_{method}.csv")
            assert not np.isnan(imputed.values).any()
            logger.info(f"Imputed Dataset saved for data set: {set_name} with method: {method}")

    logger.info("Imputation workflow finished successfully.")

if __name__ == "__main__":
    main()