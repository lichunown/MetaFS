import os
import random
import numpy as np
import torch
import torch.nn as nn
from config import config as cfg
from meta_learning.model import FeatureSelection
from trainer.utils import DatasetShell
from util.utils import DataLoaderSampler
from torch.utils.data import DataLoader
from dataloaders import SelectedDataset
from verify.verify import verification, ntimes_verification, ntimes_verification_shuffle
from util.utils import append_to_txt
import argparse
import ruamel.yaml as yaml
from baselines import FClassif, MutualInfoClassif, RFESelect, Lasso, MRMRSelect, DTRFESelect


device = None
train_set = None
valid_set = None


def init_sys():
    global device
    if cfg.sys.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(cfg.sys.device)

    random.seed(cfg.sys.seed)
    np.random.seed(cfg.sys.seed)
    torch.manual_seed(cfg.sys.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(dataset: str):
    if dataset == 'Forest':
        from dataloaders.forest import Forest
        return Forest
    elif dataset == 'P53':
        from dataloaders.p53 import P53
        return P53
    elif dataset == 'QASR':
        from dataloaders.qsar import QSAR
        return QSAR
    elif dataset == 'Gisette':
        from dataloaders.gisette import Gisette
        return Gisette
    else:
        raise FileNotFoundError(f'No dataset named {dataset}')


def main(args):
    init_sys()
    dataset = load_dataset(args.dataset)
    global train_set, valid_set
    train_set, valid_set = dataset('train'), dataset('valid')

    if args.dataset == 'forest':
        selected_nums = 27
        selectors = [FClassif(27),  MutualInfoClassif(27), Lasso(27), MRMRSelect(max_samples=5000), DTRFESelect(27, step=1)]
    elif args.dataset == 'gisette':
        selected_nums = 50
        selectors = [FClassif(50), MutualInfoClassif(50), Lasso(50), MRMRSelect(max_samples=5000), DTRFESelect(50, step=50)]
    elif args.dataset == 'p53':
        selected_nums = 100
        selectors = [FClassif(100), MutualInfoClassif(100), Lasso(100), MRMRSelect(max_samples=5000), DTRFESelect(100, step=60)]
    elif args.dataset == 'qsar':
        selected_nums = 100
        selectors = [FClassif(100), MutualInfoClassif(100), Lasso(100), DTRFESelect(100, step=10), MRMRSelect(max_samples=5000)]
    else:
        raise ValueError(f'dataset name {args.dataset} not found.')

    for selector in selectors:
        selector.fit(train_set.data, train_set.label)
        selected_ids = selector.select(selected_nums)

        with open(f'./{dataset.__class__.__name__}_baselines_select.txt', 'a+') as f:
            f.write(f'{selector.__class__.__name__}: {selected_ids}\n')
        
        train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
        test_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
        res = ntimes_verification(40, train_dataset, test_dataset, (len(selected_ids), 128, 64, 32, 2), 1024, 20000)
        print(selector.__class__.__name__, res)

        with open(f'./{dataset.__class__.__name__}_baselines.txt', 'a+') as f:
            f.write(f'{selector.__class__.__name__}: {res}\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='forest')
    # parser.add_argument('--dataset', type=str, default='all')
    args = parser.parse_args()

    main(args)