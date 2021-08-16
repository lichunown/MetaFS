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
from verify.trainer.utils.setshell import DatasetShell
import ruamel.yaml as yaml
from baselines import FClassif, MutualInfoClassif, RFESelect, Lasso, MRMRSelect, DTRFESelect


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
#     not_running_list = ['FClassif', 'MutualInfoClassif', 'Lasso', 'MRMRSelect', 'DTRFESelect', 'SelectAll']
    not_running_list = ['MutualInfoClassif','MRMRSelect', 'DTRFESelect', 'SelectAll']
#     not_running_list = ['MRMRSelect', 'DTRFESelect', 'SelectAll']
#     not_running_list = ['SelectAll']
    init_sys()
    dataset = load_dataset(args.dataset)
    global train_set, valid_set
    
    train_set, valid_set = dataset('train'), DatasetShell(dataset('valid'))
#     valid_set, test_set = valid_set.cut(0.5)
#     path = os.path.join(args.path, 'result.yaml') if os.path.isdir(args.path) else args.path
    data = ''.join(open(args.path, 'r').readlines())
    data_split = [item + ']' for item in data.split(']\n')]
    for line in data_split[:-1]:
        _res = line.split(': [')
        if len(_res) != 2:
            print(f'error in {_res}')
        name = _res[0]
        if name != 'SelectAll':
            selected_ids = [int(i.replace(',', '')) for i in _res[1][:-1].split()]
        else:
            selected_ids= range(int(_res[1].split()[-1][:-1]) + 1)
        print(f'{name}: selected:{len(selected_ids)}')
        
        if name in not_running_list:
            not_running_list.remove(name)
            
            init_sys()
            train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
            test_dataset = SelectedDataset(valid_set, select_ids=selected_ids)

            end_dim = 7 if args.dataset =='Forest' else 2

            embedding = [int(i) for i in args.embedding.split()]
            print('embedding:', embedding)

            res = ntimes_verification(40, train_dataset, test_dataset, (len(selected_ids), *embedding, end_dim), 1024, args.max_iter, device=args.device, verbose=1)
            print(args.path, res)

            with open(args.path + '_test.txt', 'a+') as f:
                f.write('******************************************************')
                f.write(f'---max_iter:{args.max_iter}-----------------------------------\n')
                f.write(f'---embedding:{args.embedding}-----------------------------------\n')
                f.write(f'{name}: {res}\n')
                f.write('******************************************************\n\n')

        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='forest')
    parser.add_argument('--path', type=str, default=None)
    parser.add_argument('--max_iter', type=int, default=1000)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('-e', '--embedding',  type=str, default="128 64 32")
    args = parser.parse_args()

    main(args)