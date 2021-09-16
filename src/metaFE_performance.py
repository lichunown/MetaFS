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


dataset = load_dataset('Gisette')
default_dir = '../params/metafe_performance/gisette'


if not os.path.exists(default_dir):
    os.makedirs(default_dir)


train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
train_loader, valid_loader = DataLoader(train_set, batch_size=128, shuffle=True), \
                             DataLoader(valid_set, batch_size=128, shuffle=True)
final_test_loader = DataLoader(test_set, batch_size=128, shuffle=True)


def train_model(dirs, estimator_class=MetaEstimator, meta_dims=128):
    model = FeatureSelection(embedding_dims=[5000, 64, 32, 2],
                             meta_dims=meta_dims, k=100,
                             train_loader=train_loader, valid_loader=valid_loader, test_loader=test_set,
                             weight_step_lr=0.0003,
                             feature_step_lr=0.2,
                             weight_early_stop_patience=300,
                             weight_early_stop_filter=0.6,
                             device='cuda', LOG_DIR=os.path.join(os.path.join(default_dir, dirs), 'logs'),
                             estimator_class=estimator_class)

    model_path = os.path.join(default_dir, dirs, 'model.pth')
    if not model.load(model_path):
        model.weight_step(max_iter=2500, subset_iter=34, check_period=1, keep_best=True)
        model.save(model_path)
    return model


def train_subsets(model, n):
    true_results = []
    subsets = model.fss.sample_subsets(100, n)
    start_time = time.time()
    for i, subset in enumerate(subsets):
        true_results.append(test_subset(subset, 10, train_set, valid_set, test_set, [100, 64, 32, 2]))
        print(f'running {i}/{len(subsets)}     remain_time: '
              f'{((time.time() - start_time) / 60) / (i + 1) * (len(subsets) - i + 1)} min')
    true_results = [item['f1'] for item in true_results]
    return subsets, true_results


def prepare_subsets(model, n=50):
    data_logging = YamlLoader(os.path.join(default_dir, 'testing_data.yaml'))
    if data_logging.exists():
        subsets = data_logging['subsets']
        true_results = data_logging['true_results']
        if len(subsets) < n:
            new_subsets, new_true_results = train_subsets(model, n - len(subsets))
            data_logging.update({
                "subsets": subsets + new_subsets.tolist(),
                "true_results": true_results + new_true_results,
            })
    else:
        subsets, true_results = train_subsets(model, n)
        data_logging.update({
            "subsets": subsets,
            "true_results": true_results,
        })
    return data_logging["subsets"], data_logging["true_results"]


###################

metafe_model = train_model('metafe_model_128', MetaEstimator, 128)
subsets, true_results = prepare_subsets(metafe_model, 50)

###################

# metafe_results = []
# for i, subset in enumerate(subsets):
#     metafe_results.append(metafe_model.evaluate_select(subset))
# data_logging.data.update({
#     "metafe_512_results": [item.f1() for item in metafe_results],
# })
# data_logging.save()
#
#
# true_seq = np.argsort([-1 * item for item in true_results])
# metafe_seq = np.argsort([-1 * item.f1() for item in metafe_results])
# RankingSimilarity(true_seq, metafe_seq).rbo()
#
# print([true_results[i] for i in metafe_seq])
# print('RBO:', RankingSimilarity(true_seq, metafe_seq).rbo())
# print('top 10 overlap:', len(set(true_seq[:10]) & set(metafe_seq[:10])) / 10)
#
# import matplotlib.pyplot as plt
# plt.plot([true_results[i] for i in metafe_seq])
# plt.show()