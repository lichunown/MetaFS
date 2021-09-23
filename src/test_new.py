import os
import sys

sys.path.append('../')
import random
import numpy as np
import torch
import torch.nn as nn
from src.config import config as cfg
# from src.meta_learning.model import FeatureSelection
from trainer.utils import DatasetShell
from src.util.utils import DataLoaderSampler
from torch.utils.data import DataLoader
from src.dataloaders import SelectedDataset
from src.verify.verify import verification, ntimes_verification
from src.util.utils import append_to_txt
import argparse
from src.verify.trainer.utils.setshell import DatasetShell
import ruamel.yaml as yaml
from src.baselines import FClassif, MutualInfoClassif, RFESelect, Lasso, MRMRSelect, DTRFESelect

train_set = None
valid_set = None
test_set = None


def init_sys():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(dataset: str):
    if dataset == 'Forest':
        from dataloaders.forest import Forest
        return Forest
    elif dataset == 'P53':
        from dataloaders.p53 import P53
        return P53
    elif dataset == 'QSAR':
        from dataloaders.qsar import QSAR
        return QSAR
    elif dataset == 'Gisette':
        from dataloaders.gisette import Gisette
        return Gisette
    else:
        raise FileNotFoundError(f'No dataset named {dataset}')


def main(args, cfg, bestsubset):
    init_sys()
    dataset = load_dataset(cfg.dataset)
    global train_set, valid_set, test_set

    train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
    selected_ids = np.array(list(bestsubset)).astype('int')

    init_sys()
    train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
    valid_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
    test_dataset = SelectedDataset(test_set, select_ids=selected_ids)

    print(f'test  len: {len(selected_ids)}')
    print(f'{train_dataset[0]}')

    if torch.cuda.is_available():
        device = args.device
    else:
        device = torch.device('cpu')
    print('dataset:', train_dataset)
    res = ntimes_verification(30, train_dataset, valid_dataset, test_dataset, cfg.globals.test_FCN_layers,
                              1024, 1000, device=device)
    print('result:', res)

    with open(os.path.join(args.dir, 'test_result.txt'), 'a+') as f:
        f.write('******************************************************')
        # f.write(f'---max_iter:{args.max_iter}-----------------------------------\n')
        # f.write(f'---embedding:{args.embedding}-----------------------------------\n')
        f.write(f'{res}\n')
        f.write('******************************************************\n\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default='../params/qsar')
    # parser.add_argument('--path', type=str, default=None)
    # parser.add_argument('--item_name', type=str, default='selected')
    # parser.add_argument('--max_iter', type=int, default=20000)
    parser.add_argument('--device', type=str, default='cuda:0')
    # parser.add_argument('-e', '--embedding', type=str, default="128 64 32")
    args = parser.parse_args()
    cfg.load_config(os.path.join(args.dir, 'config.yaml'))
    with open(os.path.join(args.dir, 'search_result.yaml')) as f:
        best_subset = yaml.load(f)
    main(args, cfg, best_subset['best_subset'])
