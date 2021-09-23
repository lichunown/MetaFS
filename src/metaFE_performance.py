import os
import sys

sys.path.append('../')
import random
import numpy as np
import torch
import torch.nn as nn
from src.config import config as cfg
from src.meta_learning.metafs2 import FeatureSelection, NormalEstimator, MetaEstimator
from trainer.utils import DatasetShell
from src.util.utils import DataLoaderSampler
from torch.utils.data import DataLoader
from src.dataloaders import SelectedDataset, load_dataset
from src.verify.verify import verification, ntimes_verification, test_subset
from src.verify.trainer.utils.setshell import DatasetShell
from src.util.utils import append_to_txt
import argparse
import ruamel.yaml as yaml
from src.config import ResultLogging, YamlLoader
from src.util.rbo import RankingSimilarity
import time
from src.config import ResultLogging



dataset = load_dataset('Gisette')
default_dir = '../params/metafe_performance/gisette'


if not os.path.exists(default_dir):
    os.makedirs(default_dir)


train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
train_loader, valid_loader = DataLoader(train_set, batch_size=128, shuffle=True), \
                             DataLoader(valid_set, batch_size=128, shuffle=True)
final_test_loader = DataLoader(test_set, batch_size=128, shuffle=True)


def train_model(dirs, estimator_class=MetaEstimator, meta_dims=128, select_k=100):
    log_dir = os.path.join(default_dir, dirs, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    model = FeatureSelection(embedding_dims=[5000, 64, 32, 2],
                             meta_dims=meta_dims, k=select_k,
                             train_loader=train_loader, valid_loader=valid_loader, test_dataset=None,
                             weight_step_lr=0.0003,
                             feature_step_lr=0.2,
                             weight_early_stop_patience=1000,
                             weight_early_stop_filter=0.6,
                             device='cuda', LOG_DIR=log_dir,
                             estimator_class=estimator_class)

    if not model.load('model.pth'):
        model.weight_step(max_iter=100000, subset_iter=34, check_period=1, keep_best=True)
        model.save('model.pth')
    return model


def train_subsets(model, n, select_k=100):
    true_results = []
    subsets = model.fss.sample_subsets(select_k, n)
    start_time = time.time()
    for i, subset in enumerate(subsets):
        true_results.append(test_subset(subset, 10, train_set, valid_set, test_set, [select_k, 64, 32, 2]))
        print(f'running {i}/{len(subsets)}     remain_time: '
              f'{((time.time() - start_time) / 60) / (i + 1) * (len(subsets) - i + 1)} min')
    true_results = [item['f1'] for item in true_results]
    return subsets, true_results


def prepare_subsets(model, n=50, select_k=100):
    data_logging = YamlLoader(os.path.join(default_dir, f'testing_data_{select_k}.yaml'))
    if data_logging.exists():
        subsets = data_logging['subsets']
        true_results = data_logging['true_results']
        if len(subsets) < n:
            new_subsets, new_true_results = train_subsets(model, n - len(subsets), select_k)
            data_logging.update({
                "subsets": subsets + new_subsets.tolist(),
                "true_results": true_results + new_true_results,
            })
    else:
        subsets, true_results = train_subsets(model, n, select_k)
        data_logging.update({
            "subsets": subsets,
            "true_results": true_results,
        })
    return data_logging["subsets"], data_logging["true_results"]


def load_baseline_subset(dataset, filter_len=None):
    baselines = ResultLogging('./baselines.yaml')
    data = baselines.data[dataset]
    res_subsets = []
    res_results = []
    for method_name in data:
        subset = data[method_name].get('selected_ids')
        evaluation = data[method_name].get('evaluation')
        if filter_len is None or len(subset) == filter_len:
            res_subsets.append(subset)
            res_results.append(evaluation)
    return res_subsets, res_results


###################

metafe_model = train_model('metafe_model_64_select50', MetaEstimator, 64, select_k=50)
subsets, true_results = prepare_subsets(metafe_model, 50, select_k=50)
good_subsets, good_true_results = load_baseline_subset('Gisette', 50)

###################

f1_ = [metafe_model.evaluate_select(subset).f1() for subset in good_subsets]
f1_true = [item['result'].get('f1') for item in good_true_results]

###################

metafe_results = []
for i, subset in enumerate(subsets):
    metafe_results.append(metafe_model.evaluate_select(subset).f1())


true_seq = np.argsort([-1 * item for item in true_results])
metafe_seq = np.argsort([-1 * item for item in metafe_results])
RankingSimilarity(true_seq, metafe_seq).rbo()


import matplotlib.pyplot as plt
plt.plot([true_results[i] for i in metafe_seq])
plt.show()
