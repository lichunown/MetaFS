import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

base_dir = os.path.join(os.path.split(__file__)[0], '../../data/qsar/')

# data = pd.read_csv(os.path.join(base_dir, 'qsar_oral_toxicity.csv'), sep=';', header=None)
# label = np.array(data[[1024]].squeeze().apply(lambda x: 0 if x == 'negative' else 1))
# data = np.array(data[np.arange(1024)])
#
# idx = np.arange(len(data))
# np.random.shuffle(idx)
#
# data = data[idx]
# label = label[idx]
#
# train_data, test_data = data[:int(0.8 * len(data))], data[int(0.8 * len(data)):]
# train_label, test_label = label[:int(0.8 * len(data))], label[int(0.8 * len(data)):]
#
# np.save(os.path.join(base_dir, 'test_data.npy'), test_data.astype('int8'))
# np.save(os.path.join(base_dir, 'test_label.npy'), test_label.astype('int8'))
#
# expand_ratio = 10
# train_data = np.concatenate([train_data, train_data[np.where(train_label == 1)].repeat(expand_ratio, 0)], 0)
# train_label = np.concatenate([train_label, np.ones(expand_ratio * len(np.where(train_label == 1)[0]))])
#
# idx = np.arange(len(train_label))
# np.random.shuffle(idx)
#
# train_label = train_label[idx]
# train_data = train_data[idx]
#
# np.save(os.path.join(base_dir, 'train_data.npy'), train_data.astype('int8'))
# np.save(os.path.join(base_dir, 'train_label.npy'), train_label.astype('int8'))


class QSAR(Dataset):
    def __init__(self, dtype='train'):
        if dtype in ['valid', 'eval', 'test']:
            dtype = 'test'
        self.data = np.load(os.path.join(base_dir, f'{dtype}_data.npy'))
        self.label = np.load(os.path.join(base_dir, f'{dtype}_label.npy'))
        # not_nan_idx = np.where(~np.isnan(self.data.mean(1)))[0]
        # self.data = self.data[not_nan_idx].astype('float32')
        # self.label = self.label[not_nan_idx].astype('int64')
        self.data = self.data.astype('float32')
        self.label = self.label.astype('int64')

    def __getitem__(self, item):
        return self.data[item], self.label[item]

    def __len__(self):
        return len(self.data)
