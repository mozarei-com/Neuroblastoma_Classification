import pandas as pd

def now():
    return pd.Timestamp.now().replace(second=0, microsecond=0)