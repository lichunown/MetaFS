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


dataset = load_dataset('QSAR')
train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
train_loader, valid_loader = DataLoader(train_set, batch_size=128, shuffle=True), \
                             DataLoader(valid_set, batch_size=128, shuffle=True)
final_test_loader = DataLoader(test_set, batch_size=128, shuffle=True)


model = FeatureSelection(embedding_dims=[1024, 64, 32, 2],
                         meta_dims=512, k=100,
                         train_loader=train_loader, valid_loader=valid_loader, test_loader=test_set,
                         weight_step_lr=0.0003,
                         feature_step_lr=0.2,
                         weight_early_stop_patience=300,
                         weight_early_stop_filter=0.6,
                         device='cuda', LOG_DIR='../params/test/qsar_metafe',
                         estimator_class=MetaEstimator)

data_logging = YamlLoader('../tmp/test_metaFE.yaml')
if data_logging.exists():
    subsets = data_logging['subsets']
    true_results = data_logging['true_results']
else:
    true_results = []
    subsets = model.fss.sample_subsets(100, 20)
    start_time = time.time()
    for i, subset in enumerate(subsets):
        true_results.append(test_subset(subset, 10, train_set, valid_set, test_set, [100, 64, 32, 2]))
        print(f'running {i}/{len(subsets)}     remain_time: '
              f'{((time.time() - start_time) / 60) / (i + 1) * (len(subsets) - i + 1)} min')
    true_results = [item['f1'] for item in true_results]
    data_logging.update({
        "subsets": subsets,
        "true_results": true_results,
    })

model.weight_step(max_iter=2500, subset_iter=34, check_period=1, keep_best=True)
metafe_results = []
for i, subset in enumerate(subsets):
    metafe_results.append(model.evaluate_select(subset))
data_logging.data.update({
    "metafe_512_results": [item.f1() for item in metafe_results],
})
data_logging.save()


true_seq = np.argsort([-1 * item for item in true_results])
metafe_seq = np.argsort([-1 * item.f1() for item in metafe_results])
RankingSimilarity(true_seq, metafe_seq).rbo()

print([true_results[i] for i in metafe_seq])
print('RBO:', RankingSimilarity(true_seq, metafe_seq).rbo())
print('top 10 overlap:', len(set(true_seq[:10]) & set(metafe_seq[:10])) / 10)

import matplotlib.pyplot as plt
plt.plot([true_results[i] for i in metafe_seq])
plt.show()