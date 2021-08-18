from src.baselines.base import FS
from src.baselines.afs.module import AFSEncoder, AFSModule
import torch
from trainer.utils import DatasetShell
from torch.utils.data import TensorDataset, DataLoader
from src.meta_learning.model import MLP
from trainer import ForwardTrainer
import torch.nn as nn
from trainer.callbacks import EarlyStopping, LogWriter
from trainer.metrics import AUC, F1
from sklearn.metrics import recall_score, precision_score
from sklearn.feature_selection import f_classif
import numpy as np


def precision(output, target):
    output = output.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    max_output_id = output.argmax(1)
    return precision_score(target, max_output_id, average='macro')


def recall(output, target):
    output = output.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    max_output_id = output.argmax(1)
    return recall_score(target, max_output_id, average='macro')


class DataloaderIter(object):
    def __init__(self, dataloader: DataLoader):
        self.dataloader = dataloader
        self.iter = self.dataloader.__iter__()

    def __next__(self):
        try:
            data = next(self.iter)[0]
        except StopIteration:
            self.iter = self.dataloader.__iter__()
            return next(self)
        return data

    def __iter__(self):
        self.iter = self.dataloader.__iter__()
        return self


class AFSelect(FS):
    def __init__(self, embedding_dim, end_dim):
        super(AFSelect, self).__init__()
        self.embedding_dim = embedding_dim
        self.end_dim = end_dim
        self.A = None

    def fit(self, x, y, eval_x=None, eval_y=None):
        dataset = DatasetShell(TensorDataset(torch.tensor(x).float(), torch.tensor(y).long()))
        eval_dataset = DatasetShell(TensorDataset(torch.tensor(eval_x).float(), torch.tensor(eval_y).long()))

        input_dim = x.shape[-1]
        model = AFSModule(AFSEncoder(input_dim, self.embedding_dim, strict=True),
                          MLP(input_dim, 64, 32, self.end_dim))

        pre_train_score = f_classif(x, y)[0]
        pre_train_score[np.where(np.isnan(pre_train_score))] = 0
        pre_train_score = (pre_train_score - np.min(pre_train_score)) / (
                    np.max(pre_train_score) - np.min(pre_train_score))
        pre_train_score = torch.FloatTensor(pre_train_score)

        def _pre_train_loss(A: torch.Tensor):
            return ((A.mean(0) - pre_train_score) ** 2).mean()

        dataloader_iter = DataloaderIter(DataLoader(TensorDataset(torch.tensor(eval_x).float()), batch_size=1024))
        optim = torch.optim.Adam(model.encoder.parameters())
        for i in range(10):
            # print(next(dataloader_iter), next(dataloader_iter).shape)
            A = model.encoder(next(dataloader_iter))
            loss = _pre_train_loss(A)
            optim.zero_grad()
            loss.backward()
            optim.step()
            print(f'\rpre_train: {i}/{100}   loss:{loss}', end='')

        trainer = ForwardTrainer(model, nn.CrossEntropyLoss(),
                                 optimizer=torch.optim.Adam(model.parameters()),
                                 callbacks=[
                                     EarlyStopping(monitor='f1', mode='max', patience=3, restore_best_weights=True),
                                     LogWriter(str(dataset), verbose=1),
                                 ], epoch_metrics=[F1(average='macro'), precision, recall],
                                 )
        trainer.train(1000, dataset, eval_dataset, batch_size=1024)

        self.A = model.encoder(torch.tensor(eval_x).float().to(trainer.device))

    def score(self):
        return self.A[0].detach().cpu().data.numpy()

    def select(self, k: int = None):
        one_idx = np.where(np.isclose(self.score(), 1))[0]
        if k is None:
            return one_idx
        if k > len(one_idx):
            return np.argsort(-1 * self.score())[:k]
        else:
            return one_idx
