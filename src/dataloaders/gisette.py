import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from dataloaders.utils import load_sparse_data, load_data, to_sparse_bin_data

import matplotlib.pyplot as plt
import pickle as pk


base_dir = os.path.join(os.path.split(__file__)[0], '../data/gisette/')


if not os.path.exists(os.path.join(base_dir, 'info.pkl')):
    data = load_data(os.path.join(base_dir, f'gisette_train.data'))
    mean = data.mean(0)
    std = data.std(0)
    with open(os.path.join(base_dir, 'info.pkl'), 'wb') as f:
        pk.dump({'mean': mean, 'std': std}, f)


with open(os.path.join(base_dir, 'info.pkl'), 'rb') as f:
    info = pk.load(f)


class Gisette(Dataset):
    mean = info['mean']
    std = info['std']

    def __init__(self, type='train', norm=True):
        if type in ['valid', 'eval', 'test']:
            type = 'valid'
        self.type = type
        self.data = load_data(os.path.join(base_dir, f'gisette_{self.type}.data'))
        self.labels = load_data(os.path.join(base_dir, f'gisette_{self.type}.labels'))

        if norm:
            self.data = (self.data - self.mean) / (self.std + 1e-8)
            # self.data[np.isnan(self.data)] = 0

        self.labels[np.where(self.labels < 0)] = 0

        self.data = self.data.astype('float32')
        self.labels = self.labels.astype('int64').reshape(-1)
        
    def __getitem__(self, item):
        return self.data[item], self.labels[item]

    def __len__(self):
        return len(self.labels)
