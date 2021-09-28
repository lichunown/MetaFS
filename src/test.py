import os
import sys

sys.path.append('../')
import random
import numpy as np
import torch
import torch.nn as nn
from src.config import config as cfg
from src.meta_learning.metafs1 import FeatureSelection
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


def main(args):
    init_sys()
    dataset = load_dataset(args.dataset)
    global train_set, valid_set, test_set
    
    train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
#     valid_set, test_set = valid_set.cut(0.5)
    path = os.path.join(args.path, 'result.yaml') if os.path.isdir(args.path) else args.path
    with open(path, 'r') as f:
        result = yaml.load(f, Loader=yaml.RoundTripLoader)
        selected_ids = np.array(result[args.item_name]).astype('int')
        
    init_sys()
    train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
    valid_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
    test_dataset = SelectedDataset(test_set, select_ids=selected_ids)

    print(f'test: {args.path}  len: {len(selected_ids)}')
    print(f'{train_dataset[0]}')
    end_dim = 7 if args.dataset =='Forest' else 2

    embedding = [int(i) for i in args.embedding.split()]
    print('embedding:', embedding)
    
    res = ntimes_verification(30, train_dataset, valid_dataset, test_dataset, (len(selected_ids), *embedding, end_dim), 1024, args.max_iter, device=args.device)
    print(args.path, res)

    with open(os.path.join(args.path, 'test_result.txt'), 'a+') as f:
        f.write('******************************************************')
        f.write(f'---max_iter:{args.max_iter}-----------------------------------\n')
        f.write(f'---embedding:{args.embedding}-----------------------------------\n')
        f.write(f'{res}\n')
        f.write('******************************************************\n\n')

        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='forest')
    parser.add_argument('--path', type=str, default=None)
    parser.add_argument('--item_name', type=str, default='selected')
    parser.add_argument('--max_iter', type=int, default=20000)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('-e', '--embedding',  type=str, default="128 64 32")
    args = parser.parse_args()

    main(args)