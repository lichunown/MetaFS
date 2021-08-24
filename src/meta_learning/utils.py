from collections import deque
import numpy as np
import pickle as pk


class BestSubset(object):
    def __init__(self, subset_cache=1000, score_cache=5):
        self.data = []
        self.best_score = -np.inf
        self.best_subset = None
        self.appear_times = 0

        self.subset_cache = subset_cache
        self.score_cache = score_cache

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

    def append(self, subset, score):
        subset = sorted(list(subset))
        for _saved_subset, scores in self.data:
            if subset == _saved_subset:
                scores.append(score)
                self.appear_times += 1
                self._update_best_subset(subset, scores)
                return

        self.appear_times = 0
        scores = deque(maxlen=self.score_cache)
        scores.append(score)
        self.data.append((subset, scores))
        self._update_best_subset(subset, scores)

        self.remove_last()
