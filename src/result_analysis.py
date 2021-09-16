from src.config import ResultLogging
import pandas
from collections import defaultdict
import pandas as pd

pd.set_option('max_colwidth', 300)
pd.set_option('display.max_columns', None)


baselines = ResultLogging('./baselines.yaml')


restore_res = defaultdict(lambda: defaultdict(dict))
for dataset, v in baselines.data.items():
    for baseline_name, values in v.items():
        if 'evaluation' in values:
            restore_res[baseline_name][dataset] = values['evaluation']['result']['precision']

restore_res = pd.DataFrame(restore_res)
