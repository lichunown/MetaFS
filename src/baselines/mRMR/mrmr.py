from baselines.base import FS
import os
import numpy as np
import pandas as pd
import sys
import shutil

if 'win' in sys.platform:
    exe_path = os.path.join(os.path.split(__file__)[0], 'mrmr_Win32.exe')
else:
    exe_path = os.path.join(os.path.split(__file__)[0], 'mrmr')


class MRMRSelect(FS):
    def __init__(self, k=None, method='MID', threshold=None, max_samples=None, max_attibutes=None):
        super(MRMRSelect, self).__init__()

        self.base_dir = '/tmp/MRMRSelect'
        if not os.path.exists(self.base_dir):
            os.makedirs(self.base_dir)

        self._path = None
        self.threshold = threshold
        self.method = method
        # method = 'MID' or 'MIQ'
        self.max_samples = max_samples
        self.max_attibutes = max_attibutes

    def __del__(self):
        if os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir, ignore_errors=True)

    def _create_check_name(self, name=None):
        if name is None:
            name = 'tmp_0.csv'
        if os.path.exists(os.path.join(self.base_dir, name)):
            _i = int(name.split('.')[0].split('_')[-1])
            return self._create_check_name(f'tmp_{_i + 1}.csv')
        else:
            return name

    def _to_tmp_file(self, x, y):
        assert len(x) == len(y)
        dim_num = x.shape[1]
        label = pd.DataFrame(y.reshape(-1, 1), columns=['class'])
        data = pd.DataFrame(x, columns=[f'v{i}' for i in range(dim_num)])
        outer = pd.concat([label, data], axis=1)
        path = os.path.join(self.base_dir, self._create_check_name())
        outer.to_csv(path, index=False)
        return path

    def fit(self, x, y, eval_x=None, eval_y=None):
        x, y = self._merge_dataset(x, y, eval_x, eval_y)
        path = self._to_tmp_file(x, y)
        self._path = path

        if self.max_samples is None:
            self.max_samples = len(x)
        if self.max_attibutes is None:
            self.max_attibutes = x.shape[1]

    def select(self, k=None):

        cmd = f'{exe_path} -i {self._path} -n {k} -m {self.method} -s {self.max_samples} -v {self.max_attibutes} '
        if self.threshold is not None:
            cmd += f'-t {self.threshold} '

        print(cmd)

        f = os.popen(cmd)
        for line in f:
            if 'mRMR features' in line:
                break
        f.readline()
        selected = []
        for i in range(k):
            order, fea, name, score = f.readline().split()
            selected.append(int(fea) - 1)
        return np.array(selected)
