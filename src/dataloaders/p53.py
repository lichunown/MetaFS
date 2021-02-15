import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from dataloaders.utils import load_sparse_data, load_data, to_sparse_bin_data

import matplotlib.pyplot as plt
import pickle as pk


base_dir = os.path.join(os.path.split(__file__)[0], '../../data/p53/')

# f = open(os.path.join(base_dir, 'K9.data'), 'r')
# wf = open(os.path.join(base_dir, 'K9_process.data'), 'w')
# for i, line in enumerate(f):
#     tmp = line[:-2].replace('?', '')
#     wf.write(tmp + '\n')
#     print(f'\r {i}/31420', end='')
# wf.close()
# f.close()
# data = pd.read_csv(os.path.join(base_dir, 'K9_process.data'), header=None, engine='c')
# label = data[[5408]].squeeze().apply(lambda x: 0 if x == 'inactive' else 1)
# label = np.array(label).reshape(-1)
# np.save(os.path.join(base_dir, 'label.npy'), label)
#
# data = np.array(data[np.arange(5408)])
# np.save(os.path.join(base_dir, 'data.npy'), data)

# idx = np.arange(len(dataset))
# np.random.shuffle(idx)
#
# data = dataset.data[idx]
# label = dataset.label[idx]
#
# train_data, test_data = data[:int(0.8 * len(data))], data[int(0.8 * len(data)):]
# train_label, test_label = label[:int(0.8 * len(data))], label[int(0.8 * len(data)):]
#
# np.save(os.path.join(base_dir, 'test_data.npy'), test_data)
# np.save(os.path.join(base_dir, 'test_label.npy'), test_label)
#
# train_data = np.concatenate([train_data, train_data[np.where(train_label == 1)].repeat(207, 0)], 0)
# train_label = np.concatenate([train_label, np.ones(207 * len(np.where(train_label == 1)[0]))])
#
# idx = np.arange(len(train_label))
# np.random.shuffle(idx)
#
# train_label = train_label[idx]
# train_data = train_data[idx]
#
# np.save(os.path.join(base_dir, 'train_data.npy'), train_data)
# np.save(os.path.join(base_dir, 'train_label.npy'), train_label)


class P53(Dataset):
    def __init__(self, dtype='train'):
        if dtype in ['valid', 'eval', 'test']:
            dtype = 'test'

        self.data = np.load(os.path.join(base_dir, f'{dtype}_data.npy'))
        self.label = np.load(os.path.join(base_dir, f'{dtype}_label.npy'))
        # self.data = pd.read_csv(os.path.join(base_dir, 'K9_process.data'), header=None, engine='c')
        not_nan_idx = np.where(~np.isnan(self.data.mean(1)))[0]
        self.data = self.data[not_nan_idx].astype('float32')
        self.label = self.label[not_nan_idx].astype('int64')

    def __getitem__(self, item):
        return self.data[item], self.label[item]

    def __len__(self):
        return len(self.data)
