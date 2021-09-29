import os
import sys

sys.path.append('../')
import random
import numpy as np
import torch
import torch.nn as nn
from src.config import config as cfg
from src.meta_learning.metafs1 import FeatureSelection, NormalEstimator, MetaEstimator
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
        from dataloaders.forest import Forest
        return Forest
    elif dataset == 'P53':
        from dataloaders.p53 import P53
        return P53
    elif dataset == 'P53_origin':
        from dataloaders.p53_origin import P53
        return P53
    elif dataset == 'QSAR':
        from dataloaders.qsar import QSAR
        return QSAR
    elif dataset == 'Gisette':
        from dataloaders.gisette import Gisette
        return Gisette
    else:
        raise FileNotFoundError(f'No dataset named {dataset}')


def final_test(selected_ids, iter=1, max_epoch=500):
    test_train_dataset = SelectedDataset(train_set, select_ids=selected_ids)
    test_test_dataset = SelectedDataset(valid_set, select_ids=selected_ids)
    train, vaild = DatasetShell(test_train_dataset).shuffle().cut(0.8)
    res = ntimes_verification(iter, train, vaild, test_test_dataset,
                              tuple(cfg.model.test_FCN_layers), 1024, max_epoch)
    return res


def callback(model: FeatureSelection, _callback_i):
    if _callback_i % cfg.callback.wait == 0:
        print(model.get_prob())
        k_res = final_test(model.select(model.k), max_epoch=1000)
        print(_callback_i, k_res)
        return k_res
    return {}


def main():
    init_sys()
    dataset = load_dataset(cfg.dataset)
    global train_set, valid_set

    train_set, valid_set = dataset('train'), dataset('valid')  # , dataset('test')

    train_loader, valid_loader = DataLoader(train_set, batch_size=cfg.model.sample_batch_size, shuffle=True), \
                                 DataLoader(valid_set, batch_size=cfg.model.sample_batch_size, shuffle=True)
    if not os.path.exists(cfg.model.save_path):
        os.makedirs(cfg.model.save_path)

    if cfg.get('model.no_meta', False):
        estimator_class = NormalEstimator
    else:
        estimator_class = MetaEstimator
    print(cfg.get('model.no_meta'), estimator_class)

    model = FeatureSelection(embedding_dims=cfg.model.embedding_dims,
                             meta_dims=cfg.model.meta_dims, k=cfg.model.select_k,
                             train_loader=train_loader, valid_loader=valid_loader,
                             weight_step_lr=cfg.model.weight_step_lr,
                             feature_step_lr=cfg.model.feature_step_lr,
                             weight_early_stop_patience=cfg.model.weight_early_stop_patience,
                             feature_early_stop_patience=cfg.model.feature_early_stop_patience,
                             weight_early_stop_filter=cfg.model.weight_early_stop_filter,
                             feature_early_stop_filter=cfg.model.feature_early_stop_filter,
                             device=device, LOG_DIR=cfg.model.save_path,
                             is_callback=cfg.callback.is_callback, estimator_class=estimator_class)

    model.weight_step(max_iter=cfg.model.first_weight_max_iter,
                      subset_iter=cfg.model.weight_subset_iter,
                      check_period=1, keep_best=cfg.get('model.first_weight_keep_best', False))
    for i in range(cfg.model.max_iter - 1):
        model.feat_step(max_iter=cfg.model.feat_max_iter, subsets_batch_size=512, batch_iter=3,
                        callback=callback, keep_best=False)

        model.weight_step(max_iter=cfg.model.weight_max_iter,
                          subset_iter=cfg.model.weight_subset_iter,
                          check_period=1, keep_best=cfg.get('model.iter_weight_keep_best', False))
        with open(os.path.join(cfg.model.save_path, 'tmp.yaml'), 'w') as f:
            yaml.dump({
                'i': i,
                'selected': [int(i) for i in model.select(cfg.model.select_k)],
                'prob': [float(i) for i in model.get_prob()],
                '_best_selected': [float(i) for i in model._best_selected],
            }, f)

    model.feat_step(max_iter=cfg.model.end_feat_max_iter, subsets_batch_size=512, batch_iter=3,
                    callback=callback, keep_best=True)
    model.save('model.pth')

    with open(os.path.join(cfg.model.save_path, 'result.yaml'), 'w') as f:
        yaml.dump({
            'sorted': [int(i) for i in model.select(cfg.model.embedding_dims[0])],
            'selected': [int(i) for i in model.select(cfg.model.select_k)],
            'prob': [float(i) for i in model.get_prob()],
            '_best_selected': [float(i) for i in model._best_selected],
        }, f)

    # selected_ids = model.select(cfg.model.select_k)
    # res_logger.update(cfg.dataset, cfg.model.save_path, {'selected_ids': selected_ids,
    #                                                      "selected_len": len(selected_ids),
    #                                                      'best_selected': model._best_selected,
    #                                                      'best_selected_len': len(model._best_selected)})
    #
    # res = final_test(model.select(cfg.model.select_k), iter=30, max_epoch=10000)
    # res_logger.update(cfg.dataset, cfg.model.save_path, {'evaluation': {"result": res, "max_iter": 2000}})
    #
    # with open(os.path.join(cfg.model.save_path, 'results.yaml'), 'w') as f:
    #     yaml.dump({
    #         'sorted': [int(i) for i in model.select(cfg.model.embedding_dims[0])],
    #         'selected': [int(i) for i in model.select(cfg.model.select_k)],
    #         'prob': [float(i) for i in model.get_prob()],
    #         'test_iter30_10000': {k: float(v) for k, v in res.items()},
    #     }, f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../model/forest.yaml')
    args = parser.parse_args()
    for ignore_string in ['1352', '169']:
        if ignore_string in args.config:
            print(f"found name {args.config}, exit.")
            exit(0)
    cfg.load_config(args.config)
    cfg.save(os.path.join(cfg.model.save_path, 'config.yaml'))
    main()
