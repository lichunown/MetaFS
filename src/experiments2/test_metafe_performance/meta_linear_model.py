import torch
import torch.nn as nn
import lightning as L
from src.meta_learning.model import MetaFirstLayer


class MetaLinearModel(L.LightningModule):
    def __init__(self, n, out_dim, loss_func=nn.CrossEntropyLoss):
        super().__init__()
        self.model = MetaFirstLayer(n, out_dim, attn_head=1)
        self.loss = loss_func()

    def forward(self, x, select=None):
        # in lightning, forward defines the prediction/inference actions
        y = self.model(x)
        return y

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop. It is independent of forward
        x, selects, y = batch
        x = torch.gather(x, 1, selects).float()
        x_hat = self.model(x, selects)
        loss = self.loss(x_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        # training_step defines the train loop. It is independent of forward
        x, selects, y = batch
        # print(batch)

        x = torch.gather(x, 1, selects)

        with torch.no_grad():
            x_hat = self.model(x, selects)
            loss = self.loss(x_hat, y)
        self.log("val_loss", loss)
        print(loss)
        return loss

    def test_step(self, batch, batch_idx):
        # training_step defines the train loop. It is independent of forward
        x, selects, y = batch
        x = torch.gather(x, 1, selects)

        with torch.no_grad():
            x_hat = self.model(x, selects)
            loss = self.loss(x_hat, y)
        self.log("test_loss", loss)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer
