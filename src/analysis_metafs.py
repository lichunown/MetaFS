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
from src.dataloaders import SelectedDataset
from src.verify.verify import verification, ntimes_verification
from src.verify.trainer.utils.setshell import DatasetShell
from src.util.utils import append_to_txt
import argparse
import ruamel.yaml as yaml
from src.config import ResultLogging
import matplotlib.pyplot as plt


device = None


def init_sys():
    global device
    if cfg.sys.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    else:
        #         device = torch.device(cfg.sys.device)
        device = torch.device('cuda')

    random.seed(cfg.sys.seed)
    np.random.seed(cfg.sys.seed)
    torch.manual_seed(cfg.sys.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(dataset: str):
    if dataset == 'Forest':
        from src.dataloaders.forest import Forest
        return Forest
    elif dataset == 'P53':
        from src.dataloaders.p53 import P53
        return P53
    elif dataset == 'QSAR':
        from src.dataloaders.qsar import QSAR
        return QSAR
    elif dataset == 'Gisette':
        from src.dataloaders.gisette import Gisette
        return Gisette
    else:
        raise FileNotFoundError(f'No dataset named {dataset}')


def final_test(selected_ids, iter=1, max_epoch=500):
    test_train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
    test_valid_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
    test_test_dataset = SelectedDataset(test_set, select_ids=selected_ids)
    res = ntimes_verification(iter, test_train_dataset, test_valid_dataset, test_test_dataset,
                              tuple(cfg.globals.test_FCN_layers), 1024, max_epoch)
    return res


def test_samples_subsets(model, max_iter=100000):
    res = {}
    counts = {}
    for i in range(max_iter):
        subset = model.fss.sample_subsets(100, 1)[0]
        subset = tuple(sorted(list(subset)))
        if subset in res:
            if subset not in counts:
                counts[subset] = i - res[subset]
        else:
            res[subset] = i
    return res, counts


cfg.load_config('../params/metafs2/gisette/topk_0995/config.yaml')


init_sys()
dataset = load_dataset(cfg.dataset)
res_logger = ResultLogging('MetaFS.yaml')
train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
for_search_valid_set, for_search_test_set = dataset(['valid1']), dataset(['valid2'])

train_loader, valid_loader = DataLoader(train_set, batch_size=cfg.globals.sample_batch_size, shuffle=True), \
                             DataLoader(valid_set, batch_size=cfg.globals.sample_batch_size, shuffle=True)
final_test_loader = DataLoader(test_set, batch_size=cfg.globals.sample_batch_size, shuffle=True)

if not os.path.exists(cfg.globals.save_path):
    os.makedirs(cfg.globals.save_path)

if cfg.get('globals.no_meta', False):
    estimator_class = NormalEstimator
else:
    estimator_class = MetaEstimator
print(cfg.get('globals.no_meta'), estimator_class)

model = FeatureSelection(embedding_dims=cfg.metafe.embedding_dims,
                         meta_dims=cfg.metafe.meta_dims, k=cfg.globals.select_k,
                         train_loader=train_loader, valid_loader=valid_loader,
                         # test_dataset=(for_search_valid_set, for_search_test_set),
                         test_dataset=None,
                         weight_step_lr=cfg.metafe.step_lr,
                         feature_step_lr=cfg.fss.step_lr,
                         weight_early_stop_patience=cfg.metafe.early_stop_patience,
                         weight_early_stop_filter=cfg.metafe.early_stop_filter,
                         device=device, LOG_DIR='./tmp',
                         estimator_class=estimator_class)

model.load('model.pth', cfg.globals.save_path)

# a, b = test_samples_subsets(model)
# np.mean(list(b.values())), np.std(list(b.values()))
# plt.hist(list(b.values()), 200)

### 0.98的话，> 100000 会采样重复
### 0.99的话, 会采样重复, 最小10484次, 采到重复的样本
### 0.995的话，26937 +- 22674 会采样重复, 最小18次, 采到重复的样本

######################################

model.search(1000)