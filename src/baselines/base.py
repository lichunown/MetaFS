from sklearn.feature_selection import SelectKBest, f_classif, chi2, mutual_info_classif
from scipy.stats import pearsonr
import numpy as np
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel


class FS(object):
    def __init__(self, k=None):
        pass

    def _merge_dataset(self, x, y, eval_x=None, eval_y=None):
        if eval_x is not None:
            x = np.concatenate([x, eval_x])
        if eval_y is not None:
            y = np.concatenate([y, eval_y])
        return x, y

    def fit(self, x, y, eval_x=None, eval_y=None):
        pass

    def select(self, k=None):
        pass


class FClassif(FS):
    def __init__(self, k):
        super(FClassif, self).__init__()
        self.selector = SelectKBest(score_func=f_classif, k=k)

    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        self.selector.fit(x, y)

    def select(self, k=None):
        return self.selector.get_support(True)


class MutualInfoClassif(FS):
    def __init__(self, k):
        super(MutualInfoClassif, self).__init__()
        self.selector = SelectKBest(score_func=mutual_info_classif, k=k)

    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        self.selector.fit(x, y)

    def select(self, k=None):
        return self.selector.get_support(True)


# class PearsonrClassif(FS):
#     def __init__(self, k):
#         super(PearsonrClassif, self).__init__()
#         self.selector = SelectKBest(lambda X, Y: np.array(map(lambda x: pearsonr(x, Y), X.T)).T, k=k)
#
#     def fit(self, x, y):
#         self.selector.fit(x, y)
#
#     def select(self, k=None):
#         return self.selector.get_support(True)


class RFESelect(FS):
    def __init__(self, k):
        super(RFESelect, self).__init__()
        self.selector = RFE(estimator=LogisticRegression(), n_features_to_select=k)

    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        self.selector.fit(x, y)

    def select(self, k=None):
        return np.where(self.selector.support_)[0]


class DTRFESelect(FS):
    def __init__(self, k, **kwargs):
        super(DTRFESelect, self).__init__()
        self.selector = RFE(estimator=DecisionTreeClassifier(), n_features_to_select=k, **kwargs)

    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        self.selector.fit(x, y)

    def select(self, k=None):
        return np.where(self.selector.support_)[0]


class Lasso(FS):
    def __init__(self, k=None, C=1):
        super(Lasso, self).__init__()
        self.clf = LogisticRegression(solver='saga', penalty='l1', C=C)

    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        self.clf.fit(x, y)

    def select(self, k=None):
        coef_ = np.sum(np.abs(self.clf.coef_), 0)
        sorted_score_id = sorted(zip(coef_, np.arange(len(coef_))), key=lambda x: abs(x[0]), reverse=True)
        not_equal_to_zeros = list(filter(lambda x: x[0] != 0, sorted_score_id))
        selected_ids = [item[1] for item in not_equal_to_zeros]
        return selected_ids


class SelectAll(FS):
    def __init__(self, k=None):
        super(SelectAll, self).__init__()
        self.dims = None
        
    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        self.dims = x.shape[1]

    def select(self, k=None):
        return np.arange(self.dims)

    
# __all__ = ['FClassif', 'MutualInfoClassif', 'PearsonrClassif', 'RFESelect', 'Lasso', 'DTRFESelect', 'SelectAll']
