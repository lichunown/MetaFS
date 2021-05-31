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
from baselines import FClassif, MutualInfoClassif, RFESelect, Lasso, MRMRSelect, DTRFESelect, SelectAll


train_set = None
valid_set = None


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


def main(args):
    init_sys()
    dataset = load_dataset(args.dataset)
    global train_set, valid_set
    train_set, valid_set = dataset('train'), dataset('valid')

    if args.dataset == 'Forest':
        selected_nums = 27 
        selectors = [FClassif(27),  MutualInfoClassif(27), Lasso(27), MRMRSelect(max_samples=5000), DTRFESelect(27, step=1), SelectAll()]
    elif args.dataset == 'Gisette':
        selected_nums = 50 
        selectors = [FClassif(50), MutualInfoClassif(50), Lasso(50), MRMRSelect(max_samples=5000), DTRFESelect(50, step=50), SelectAll()]
    elif args.dataset == 'P53':
        selected_nums = 100  
        selectors = [FClassif(100), MutualInfoClassif(100), Lasso(100), MRMRSelect(max_samples=5000), DTRFESelect(100, step=60), SelectAll()]
    elif args.dataset == 'QSAR':
        selected_nums = 100  
        selectors = [FClassif(100), MutualInfoClassif(100), Lasso(100), DTRFESelect(100, step=10), MRMRSelect(max_samples=5000), SelectAll()]
    else:
        raise ValueError(f'dataset name {args.dataset} not found.')
    
    for selector in selectors:
        init_sys()
        
        data = np.concatenate([train_set.data, valid_set.data])
        label = np.concatenate([train_set.label, valid_set.label])
        idx = np.arange(len(data))
        np.random.shuffle(idx)
        data = data[idx]
        label = label[idx]
        
        selector.fit(data, label)
        selected_ids = selector.select(selected_nums)

        with open(f'./{train_set.__class__.__name__}_baselines_select.txt', 'a+') as f:
            f.write(f'{selector.__class__.__name__}: {selected_ids}\n')
        
        train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
        test_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
        
        end_dim = 7 if args.dataset =='Forest' else 2
        
        res = ntimes_verification(40, train_dataset, test_dataset, (len(selected_ids), 128, 64, 32, end_dim), 1024, args.max_iter, device=args.device)
        print(selector.__class__.__name__, res)

        with open(f'./{train_set.__class__.__name__}_baselines.txt', 'a+') as f:
            f.write(f'{selector.__class__.__name__}(max_iter:{args.max_iter}): {res}\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='forest')
    parser.add_argument('--max_iter', type=int, default=20000)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    main(args)