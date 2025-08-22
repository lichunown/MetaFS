import json
import os

from lightning.pytorch.callbacks import EarlyStopping
from torch.utils.data import DataLoader

from src.meta_learning.model import MetaFirstLayer
from src.meta_learning.metafs2 import FSS
import torch
import torch.nn as nn
import lightning as L
from src.dataloaders.forest import Forest
from src.experiments2.random_datasets import SelectDataset, RandomDataset
from src.experiments2.test_metafe_performance.linear_model import LinearModel
from src.experiments2.test_metafe_performance.meta_linear_model import MetaLinearModel


train_dataset, valid_dataset, test_dataset = Forest('train'), Forest('valid'), Forest('test')
max_feature_num = train_dataset[0][0].shape[0]

dataset_name = train_dataset.__class__.__name__
ground_truth_sample_nums = 100
select_nums = [1, 5, 10, 15, 20, 25, 30, 35, 40]
batch_size = 256


fss = FSS(max_feature_num)
for select_idx, select_num in enumerate(select_nums):
    save_dir_path = f'./{dataset_name}/select_{select_num}'
    os.makedirs(save_dir_path, exist_ok=True)

    cached_data = []
    for _ in range(ground_truth_sample_nums):
        select = torch.tensor(fss.sample_subsets(select_num)[0])
        part_train_dataset, part_valid_dataset, part_test_dataset = SelectDataset(train_dataset, select), SelectDataset(valid_dataset, select), SelectDataset(test_dataset, select)
        linear_model = LinearModel(len(select), 7, nn.CrossEntropyLoss)

        trainer = L.Trainer(accelerator="gpu", callbacks=[EarlyStopping(monitor="val_loss", mode="min")])
        trainer.fit(linear_model, DataLoader(part_train_dataset, batch_size=batch_size), DataLoader(part_valid_dataset, batch_size=batch_size))
        test_res = trainer.test(linear_model, dataloaders=DataLoader(part_test_dataset))
        # break
        with open(os.path.join(save_dir_path, 'linear.txt'), 'a') as f:
            cached_data.append({
                'select': select,
                'origin_loss': test_res[0]['test_loss']
            })
            f.write(json.dumps({'select': select.tolist(), 'origin_loss': test_res[0]['test_loss']}) + '\n')

    part_train_dataset, part_valid_dataset, part_test_dataset = RandomDataset(train_dataset, select_num), RandomDataset(valid_dataset, select_num), RandomDataset(test_dataset, select_num)
    meta_linear_model = MetaLinearModel(max_feature_num, 7, nn.CrossEntropyLoss)
    trainer = L.Trainer(accelerator="gpu", callbacks=[EarlyStopping(monitor="val_loss", mode="min")])
    trainer.fit(meta_linear_model, DataLoader(part_train_dataset, batch_size=batch_size),
                DataLoader(part_valid_dataset, batch_size=batch_size))
    trainer.save_checkpoint(os.path.join(save_dir_path, 'meta.ckpt'))

    for item in cached_data:
        select = item['select']
        origin_loss = item['origin_loss']
        meta_res = trainer.test(meta_linear_model, dataloaders=DataLoader(SelectDataset(test_dataset, select)))
        item.update({'meta_loss': meta_res[0]['test_loss'], 'select': select.tolist()})

    with open(os.path.join(save_dir_path, 'eval_info.json'), 'w') as f:
        json.dump(cached_data, f)

