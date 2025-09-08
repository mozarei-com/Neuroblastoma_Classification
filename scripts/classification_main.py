from time import time
from nb_classification.data_handler.data_preparation import load_raw_data, get_variable_types
from nb_classification.models.classification_models import Models
from nb_classification.models.classification import Classification, Selectors
from nb_classification.settings.settings import TARGET_VARIABLE
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


logger.info(f"Classification workflow for {TARGET_VARIABLE} started.")
start = time()

imputation_methods = ['MICE', 'KNN']
balancing_methods = ['SMOTENC', 'passthrough']
feature_selection_methods = [Selectors.CHI2,
                             Selectors.MI,
                             Selectors.LASSO, 
                             Selectors.PASSTHROUGH]

# feature_selection_methods = [Selectors.RF]

# model_list = [Models.CART, Models.LR, Models.RF, Models.KNN, Models.SVC, 
#               Models.GB, 
#             #   Models.CAT, 
#               Models.XGB, 
#             #   Models.LGBM, 
#               Models.MLP]

# model_list = [Models.LGBM]

model_list = [Models.VHE, Models.SHE]

var_types = get_variable_types()


Classification.iterative_evaluation(imputation_methods, balancing_methods,
                                    feature_selection_methods, model_list,
                                    var_types, shap_explain = True)

end = time()
hours, rem = divmod(end - start, 3600)
minutes, seconds = divmod(rem, 60)
logger.info(f"Total time: {int(hours):0>2}:{int(minutes):0>2}:{int(seconds):0>2}")
logger.info(f"Classification Workflow for {TARGET_VARIABLE} finished.")

