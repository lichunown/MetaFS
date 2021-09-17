import os
import sys

sys.path.append('../')
import random
import numpy as np
import torch
import torch.nn as nn
from src.config import config as cfg
from src.meta_learning.metafs2 import FeatureSelection, NormalEstimator, MetaEstimator
from trainer.utils import DatasetShell
from src.util.utils import DataLoaderSampler
from torch.utils.data import DataLoader
from src.dataloaders import SelectedDataset
from src.verify.verify import verification, ntimes_verification
from src.verify.trainer.utils.setshell import DatasetShell
from src.util.utils import append_to_txt
import argparse
import ruamel.yaml as yaml
from src.config import ResultLogging


device = None
train_set = None
valid_set = None
test_set = None


def init_sys():
    global device
    if cfg.sys.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    else:
        #         device = torch.device(cfg.sys.device)
        device = torch.device('cuda')

    random.seed(cfg.sys.seed)
    np.random.seed(cfg.sys.seed)
    torch.manual_seed(cfg.sys.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(dataset: str):
    if dataset == 'Forest':
        from src.dataloaders.forest import Forest
        return Forest
    elif dataset == 'P53':
        from src.dataloaders.p53 import P53
        return P53
    elif dataset == 'QSAR':
        from src.dataloaders.qsar import QSAR
        return QSAR
    elif dataset == 'Gisette':
        from src.dataloaders.gisette import Gisette
        return Gisette
    else:
        raise FileNotFoundError(f'No dataset named {dataset}')


def final_test(selected_ids, iter=1, max_epoch=500):
    test_train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
    test_valid_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
    test_test_dataset = SelectedDataset(test_set, select_ids=selected_ids)
    res = ntimes_verification(iter, test_train_dataset, test_valid_dataset, test_test_dataset,
                              tuple(cfg.globals.test_FCN_layers), 1024, max_epoch)
    return res


def main():
    init_sys()
    dataset = load_dataset(cfg.dataset)
    global train_set, valid_set, test_set
    res_logger = ResultLogging('MetaFS.yaml')
    train_set, valid_set, test_set = dataset('train'), dataset(['valid1', 'valid2']), dataset('test')
    for_search_valid_set, for_search_test_set = dataset(['valid1']), dataset(['valid2'])

    # train_set, valid_set, test_set = dataset('train'), dataset('valid1'), dataset('valid2')
    # final_test_set = dataset('test')
    train_loader, valid_loader = DataLoader(train_set, batch_size=cfg.globals.sample_batch_size, shuffle=True), \
                                 DataLoader(valid_set, batch_size=cfg.globals.sample_batch_size, shuffle=True)
    final_test_loader = DataLoader(test_set, batch_size=cfg.globals.sample_batch_size, shuffle=True)

    if not os.path.exists(cfg.globals.save_path):
        os.makedirs(cfg.globals.save_path)

    if cfg.get('globals.no_meta', False):
        estimator_class = NormalEstimator
    else:
        estimator_class = MetaEstimator
    print(cfg.get('globals.no_meta'), estimator_class)

    model = FeatureSelection(embedding_dims=cfg.metafe.embedding_dims,
                             meta_dims=cfg.metafe.meta_dims, k=cfg.globals.select_k,
                             train_loader=train_loader, valid_loader=valid_loader,
                             test_dataset=(for_search_valid_set, for_search_test_set),
                             weight_step_lr=cfg.metafe.step_lr,
                             feature_step_lr=cfg.fss.step_lr,
                             weight_early_stop_patience=cfg.metafe.early_stop_patience,
                             weight_early_stop_filter=cfg.metafe.early_stop_filter,
                             device=device, LOG_DIR=cfg.globals.save_path,
                             estimator_class=estimator_class)

    model.weight_step(max_iter=cfg.metafe.pre_train_iter,
                      subset_iter=cfg.metafe.subset_batch,
                      check_period=1, keep_best=cfg.metafe.keep_best)

    model.save('model_none_fss.pth')
    model.feat_step(max_iter=cfg.fss.train_iter, subsets_batch_size=512, batch_iter=3, top_k_p=cfg.fss.top_k_p)
    model.save(f'model_{cfg.fss.top_k_p}_fss.pth')

    model.search(cfg.search.final_search_iter, cfg.search.early_stop_search, final_test_loader)

    # for i in range(cfg.globals.global_iter - 1):
    #     print(f'Global_iter: {i+1}/{cfg.globals.global_iter}')
    #     model.feat_step(max_iter=cfg.fss.train_iter, subsets_batch_size=512, batch_iter=3,
    #                     feat_min_err_rate=cfg.fss.min_err_rate)
    #     print(f'Global_iter: {i + 1}/{cfg.globals.global_iter}')
    #     model.search(cfg.search.search_iter, cfg.search.early_stop_search)
    #     if cfg.get('metafe.reset_after_iteration', False):
    #         model.reset_metafe()
    #     print(f'Global_iter: {i + 1}/{cfg.globals.global_iter}')
    #     model.weight_step(max_iter=cfg.metafe.train_iter,
    #                       subset_iter=cfg.metafe.subset_batch,
    #                       check_period=1, keep_best=cfg.metafe.keep_best)

    # model.search(cfg.search.final_search_iter, cfg.search.early_stop_search, final_test_loader)
    model.save('model.pth')

    with open(os.path.join(cfg.globals.save_path, 'result.yaml'), 'w') as f:
        yaml.dump({
            'selected': [int(i) for i in model.select()],
            'prob': [float(i) for i in model.get_prob()],
        }, f)

    res_logger.update(cfg.dataset, cfg.globals.save_path, {'selected_ids': model.select(),
                                                           "selected_len": len(model.select())})

    res = final_test(model.select(), iter=30, max_epoch=10000)
    res_logger.update(cfg.dataset, cfg.globals.save_path, {'evaluation': {"result": res, "max_iter": 2000}})

    with open(os.path.join(cfg.globals.save_path, 'results.yaml'), 'w') as f:
        yaml.dump({
            'selected': [int(i) for i in model.select()],
            'prob': [float(i) for i in model.get_prob()],
            'test_iter30_10000': {k: float(v) for k, v in res.items()},
        }, f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    args = parser.parse_args()

    cfg.load_config(args.config)
    cfg.save(os.path.join(cfg.globals.save_path, 'config.yaml'))
    main()
