from nb_classification.data_handler.data_preparation import load_raw_data
from nb_classification.models.classification import Classification, Models, Selectors
from nb_classification.settings.settings import TARGET_VARIABLE
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()

raw_data = load_raw_data()
logger.info(f"Starting Classification Workflow for {TARGET_VARIABLE} with shape: {raw_data.shape}")
df = raw_data.copy()
train = df.drop(columns = [TARGET_VARIABLE])
imputation_methods = ['MICE', 'KNN']
balancing_methods = ['SMOTENC', 'passthrough']
feature_selection_methods = [Selectors.LASSO, Selectors.CHI2, Selectors.MI, Selectors.PASSTHROUGH]
# model_list = [Models.CART, Models.LR, Models.RF, Models.KNN, Models.GNB,
#               Models.MNB, Models.SVC, Models.GB, Models.XGB, Models.CAT,
#               Models.LGBM, Models.MLP]
model_list = [Models.XGB]
nominal_vars = ['Primary Tumor Site', 'Stage', 'Metastasis Site', 'Surgical Margin']
ordinal_vars = ['Age', 'Extent of Tumor Resection', 'Differentiation', 'Tumor Size', 'COG']
var_types = [
    'nominal' if col in nominal_vars
    else 'ordinal' if col in ordinal_vars
    else 'binary'
    for col in train.columns
]


Classification.iterative_evaluation(imputation_methods, balancing_methods,
                                    feature_selection_methods, model_list,
                                    var_types, shap_explain = False)

