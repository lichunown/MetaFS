import ruamel.yaml as yaml
from collections import namedtuple
import os


dataset_dir = '../data'


def dict_to_namedtuple(dic: dict):
    dicts = namedtuple('tuple', dic.keys())
    result = {}

    for k, v in dic.items():
        if isinstance(v, dict):
            v = dict_to_namedtuple(v)
        elif v in ['True', 'true']:
            v = True
        elif v in ['False', 'false']:
            v = False
        else:
            pass
        result[k] = v
    return dicts(**result)


class Config(object):
    def __init__(self):
        self.setting = None
        self._files = None

    def load_config(self, path):
        with open(path, 'r') as f:
            setting = yaml.load(f, Loader=yaml.RoundTripLoader)
        self.setting = dict_to_namedtuple(setting)

        with open(path, 'r') as f:
            self._files = ''.join(f.readlines())

    def __getattr__(self, item):
        return self.setting.__getattribute__(item)
    
    def get(self, name, default=None):
        root = self.setting
        for part_name in name.split('.'):
            try:
                root = root.__getattribute__(part_name)
            except Exception:
                return default
        return root
        
    def save(self, path):
        parent_dir = os.path.split(path)[0]
        if not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
        with open(path, 'w') as f:
            f.write(self._files)


config = Config()
