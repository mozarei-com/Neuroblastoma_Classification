import pandas as pd

def now(str_output: bool = False):
    now_datetime = pd.Timestamp.now().replace(second=0, microsecond=0)
    now_str = str(now_datetime).replace(':', '_')
    return now_str if str_output else now_datetime