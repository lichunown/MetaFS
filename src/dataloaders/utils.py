import numpy as np
from torch.utils.data import Dataset
from verify.trainer.utils import SubShell
import torch


def load_sparse_data(path, dims=20000):
    with open(path) as f:
        f_data = f.readlines()

    length = len(f_data)

    data = np.zeros([length, dims])
    for i in range(length):
        for item in f_data[i].strip().split():
            k, v = item.split(':')

            data[i, int(k) - 1] = float(v)

    return data


def to_sparse_bin_data(data, dims):
    if isinstance(data[0], (np.ndarray, list)):
        return np.array([to_sparse_bin_data(item, dims) for item in data])

    result = np.zeros([dims])
    result[np.array(data).astype('int')] = 1
    return result


def load_data(path):
    r = []
    with open(path) as f:
        for line in f:
            r.append([float(item) for item in line.strip().split()])

    return np.array(r)


class SelectedDataset(Dataset):
    def __init__(self, *datasets, select_ids=None):
        self.dataset = SubShell(*datasets)
        self.select_ids = select_ids

    def __getitem__(self, item):
        x, y = self.dataset[item]
        if isinstance(x, torch.Tensor):
            return x[self.select_ids].float(), y
        return x[self.select_ids].astype('float32'), int(y)

    def __len__(self):
        return self.dataset.__len__()


class MaskDataset(Dataset):
    def __init__(self, *datasets, select_ids=None):
        self.dataset = SubShell(*datasets)
        self.select_ids = select_ids
        self.not_selected_ids = list(set(np.arange(self.dataset[0][0].shape[-1])) - set(select_ids))
        self.decay = len(select_ids) / self.dataset[0][0].shape[-1]
        
    def __getitem__(self, item):
        x, y = self.dataset[item]
        x[self.not_selected_ids] = 0
        x = x / self.decay
        
        if isinstance(x, torch.Tensor):
            return x.float(), y
        return x.astype('float32'), int(y)

    def __len__(self):
        return self.dataset.__len__()
