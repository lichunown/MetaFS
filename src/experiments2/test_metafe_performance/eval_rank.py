import json
import numpy as np


data_path = './Forest/select_20/eval_info.json'

with open(data_path, 'r') as f:
    data = json.load(f)

ground_truth_loss = [(i, item['origin_loss']) for i, item in enumerate(data)]
meta_res_loss = [(i, item['meta_loss']) for i, item in enumerate(data)]

sorted_ground_loss = sorted(ground_truth_loss, key=lambda x: x[1])
sorted_meta_res_loss = sorted(meta_res_loss, key=lambda x: x[1])

np.where(np.array(sorted_meta_res_loss)[:, 0] == sorted_ground_loss[0][0])

