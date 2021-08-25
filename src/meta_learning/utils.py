from collections import deque
import numpy as np
import torch
import ruamel.yaml as yaml


def is_same_subset(sub1, sub2):
    sub1 = sorted(list(sub1))
    sub2 = sorted(list(sub2))
    return sub1 == sub2


def count_subsets(subsets):
    if isinstance(subsets, torch.Tensor):
        subsets = subsets.detach().cpu().numpy().tolist()

    diff_array = np.ones(len(subsets)) * np.nan
    diff_array[0] = 0

    for i in range(1, len(subsets)):
        for j in set(list(diff_array[:i].astype('int'))):
            if is_same_subset(subsets[i], subsets[j]):
                diff_array[i] = diff_array[j]
                break
        if np.isnan(diff_array[i]):
            diff_array[i] = i
    return len(set(list(diff_array)))


class BestSubset(object):
    def __init__(self, subset_cache=1000, score_cache=5):
        self.data = []
        self.best_score = -np.inf
        self.best_subset = None
        self.appear_times = 0

        self.subset_cache = subset_cache
        self.score_cache = score_cache

    def save(self, path):
        with open(path, 'w') as f:
            yaml.dump({
                'best_score': self.best_score,
                'best_subset': self.best_subset,
                'appear_times': self.appear_times,
                'data': self.data,
            }, f)

    def remove_last(self):
        min_idx = None
        min_score = np.inf
        if len(self.data) > self.subset_cache:
            for i, (_saved_subset, scores) in enumerate(self.data):
                s = np.mean(scores)
                if s < min_score:
                    min_score = s
                    min_idx = i
            self.data.pop(min_idx)

    def _update_best_subset(self, subset, scores):
        if np.mean(scores) >= self.best_score:
            self.best_subset = subset
            self.best_score = np.mean(scores)
            return self.best_score

    def append(self, subset, score):
        if isinstance(subset, torch.Tensor):
            subset = subset.detach().cpu().numpy().tolist()
        subset = sorted(list(subset))
        for _saved_subset, scores in self.data:
            if subset == _saved_subset:
                scores.append(score)
                self.appear_times += 1
                return self._update_best_subset(subset, scores)

        self.appear_times = 0
        scores = deque(maxlen=self.score_cache)
        scores.append(score)
        self.data.append((subset, scores))
        res = self._update_best_subset(subset, scores)

        self.remove_last()
        return res
