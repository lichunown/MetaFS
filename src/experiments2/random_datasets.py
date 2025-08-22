from torch.utils.data import Dataset
from src.meta_learning.metafs2 import FSS


class SelectDataset(Dataset):
    def __init__(self, dataset, select_dim):
        self.dataset = dataset
        self.select_dim = select_dim

    def __getitem__(self, item):
        x, y = self.dataset[item]
        # x = x[self.select_dim]
        return x, self.select_dim, y

    def __len__(self):
        return len(self.dataset)


class RandomDataset(Dataset):
    def __init__(self, dataset, k, n=None, expand_coef=10):
        self.dataset = dataset
        self.k = k
        if n is None:
            n = self.dataset[0][0].shape[-1]
        self.fss = FSS(n)
        self.expand_coef = expand_coef

    def __getitem__(self, item):
        item = item % len(self.dataset)
        x, y = self.dataset[item]
        # x = x[self.select_dim]
        return x, self.fss.sample_subsets(self.k, 1)[0], y

    def __len__(self):
        return len(self.dataset) * self.expand_coef