import os
import sys
sys.path.append('../')
sys.path.append('../../')
import random
import numpy as np
import torch
import torch.nn as nn
from src.config import config as cfg
from trainer.utils import DatasetShell
from src.util.utils import DataLoaderSampler
from torch.utils.data import DataLoader
from src.dataloaders import SelectedDataset
from src.verify.verify import verification, ntimes_verification
from src.util.utils import append_to_txt
import argparse
import ruamel.yaml as yaml
from src.baselines import FClassif, MutualInfoClassif, Lasso, MRMRSelect, DTRFESelect, SelectAll, AFSelect, PSOSelect
from src.config import ResultLogging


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


def main(args):
    init_sys()
    dataset = load_dataset(args.dataset)
    global train_set, valid_set
    train_set, valid_set = dataset('train'), dataset(['valid1', 'valid2'])

    if args.dataset == 'Gisette':
        selected_nums = 100
        selectors = [Lasso(C=0.03),
                     FClassif(100), MutualInfoClassif(100), MRMRSelect(), DTRFESelect(100, step=50), SelectAll(),
                     AFSelect(128, 2), PSOSelect(N=10, T=100, thres=0.05),
                     ]

    elif args.dataset == 'P53':
        selected_nums = 100  
        selectors = [
                    FClassif(100),
            MutualInfoClassif(100),
                     MRMRSelect(),
                    Lasso(C=0.02),
                    DTRFESelect(100, step=60),
                     SelectAll(), AFSelect(128, 2), PSOSelect(N=10, T=100, thres=0.1)]
    elif args.dataset == 'QSAR':
        selected_nums = 100  
        selectors = [Lasso(C=0.08),
                       FClassif(100), MutualInfoClassif(100), MRMRSelect(), DTRFESelect(100, step=10), SelectAll(),
                     AFSelect(128, 2), PSOSelect(N=10, T=100, thres=0.1)]
    else:
        raise ValueError(f'dataset name {args.dataset} not found.')
    
    for selector in selectors:
        init_sys()
        print(f'{selector.__class__.__name__}:')
        selector.fit(train_set.data, train_set.label, valid_set.data, valid_set.label)
        selected_ids = selector.select(selected_nums)

        print(f'selected: {len(selected_ids)}')
        log = ResultLogging('baselines.yaml')
        log.update(args.dataset, selector.__class__.__name__,
                   {'selected_ids': selected_ids, "selected_len": len(selected_ids)})

        train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
        valid_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
        test_dataset = SelectedDataset(dataset('test'), select_ids=selected_ids)

        end_dim = 7 if args.dataset =='Forest' else 2
        
        res = ntimes_verification(30, train_dataset, valid_dataset, test_dataset,
                                  (len(selected_ids), 128, 64, 32, end_dim), 1024, args.max_iter, device=args.device)
        print(selector.__class__.__name__, res)

        log.update(args.dataset, selector.__class__.__name__, {'evaluation': {"result": res, "max_iter": args.max_iter}})
        with open(f'./{train_set.__class__.__name__}_baselines.txt', 'a+') as f:
            f.write(f'{selector.__class__.__name__}(max_iter:{args.max_iter}): {res}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='forest')
    parser.add_argument('--max_iter', type=int, default=20000)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    main(args)