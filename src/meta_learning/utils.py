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
    subsets = [tuple(subset) for subset in subsets]
    return len(set(subsets))

    # for i in range(1, len(subsets)):
    #     for j in set(list(diff_array[:i].astype('int'))):
    #         if is_same_subset(subsets[i], subsets[j]):
    #             diff_array[i] = diff_array[j]
    #             break
    #     if np.isnan(diff_array[i]):
    #         diff_array[i] = i
    # return len(set(list(diff_array)))


class BestSubset(object):
    def __init__(self, subset_cache=1000, score_cache=5):
        self.data = []
        self.true_data = {}
        self.best_score = -np.inf
        self.best_subset = None
        self.non_appear_times = 0

        self.subset_cache = subset_cache
        self.score_cache = score_cache

    def add_true_result(self, subset, result):
        subset = tuple(sorted(list(subset)))
        if subset not in self.true_data:
            self.true_data[subset] = []
        self.true_data[subset].append(result)

    def true_subset_nums(self, subset):
        subset = tuple(sorted(list(subset)))
        if subset in self.true_data:
            return len(self.true_data[subset])
        return 0

    @property
    def maintained_subsets(self):
        return [item[0] for item in self.data]

    def _change_data(self, data):
        if isinstance(data, dict):
            return {k: self._change_data(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self._change_data(item) for item in data]
        if isinstance(data, np.ndarray) or isinstance(data, np.number):
            return data.tolist()
        return data

    def save(self, path):
        with open(path, 'w') as f:
            yaml.dump(self._change_data({
                'best_score': self.best_score,
                'best_subset': self.best_subset,
                'appear_times': self.non_appear_times,
                'data': self.data,
            }), f)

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
        self.non_appear_times += 1
        if np.mean(scores) >= self.best_score:
            self.non_appear_times = 0
            self.best_subset = subset
            self.best_score = np.mean(scores)
            return self.best_score

    def append(self, subset, score):
        if isinstance(subset, torch.Tensor):
            subset = subset.detach().cpu().numpy().tolist()
        subset = set(list(subset))
        for _saved_subset, scores in self.data:
            if subset == _saved_subset:
                scores.append(score)
                return self._update_best_subset(subset, scores)

        scores = deque(maxlen=self.score_cache)
        scores.append(score)
        self.data.append((subset, scores))
        res = self._update_best_subset(subset, scores)

        self.remove_last()
        return res
