import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import os
from typing import Optional, Type, Callable, Union
# from src.util.tb_log import TBWritter
# from src.util.metric import Metric
# from src.util.utils import EarlyStopping, DataLoaderSampler
# import sys
import math
import torch.nn.functional as F
from einops import einsum


class MLP(nn.Sequential):
    r"""Multilayer perceptron.

    Args:
        input_size: size of each input sample
        hidden_sizes: sizes of each modules, the last one is the size of the MLP layer
        act_class: the class of the activation function
        out_act: whether applying the activation function on the output.

    Inputs: input
        - input: a Tensor with shape [batch_size, input_size]

    Outputs: output
        - output: a Tensor with shape [batch_size, hidden_sizes[-1]]
    """

    def __init__(
            self,
            input_size: int,
            *hidden_sizes: int,
            act_class: Optional[Type[nn.Module]] = None,
            out_act: Union[bool, Callable] = False,
            dropout: Optional[float] = None,
            linear_class: nn.Module = nn.Linear,
    ):
        r"""Initialize a MLP layer

        Args:
            input_size: size of each input sample
            hidden_sizes: sizes of each modules, the last one is the size of the MLP layer
            act_class: the class of the activation function
            out_act: whether applying the activation function on the output.
        """
        layers = []
        hidden_sizes = [input_size] + list(hidden_sizes)
        for i in range(1, len(hidden_sizes)):
            layers.append(linear_class(hidden_sizes[i - 1], hidden_sizes[i]))
            if (act_class is not None) and (i < len(hidden_sizes) - 1):
                layers.append(act_class())
            if dropout is not None:
                layers.append(nn.Dropout(dropout))
        if isinstance(out_act, bool):
            if out_act:
                layers.append(act_class())
        elif callable(out_act):
            layers.append(out_act())
        else:
            raise ValueError('`out_act` must be a bool value or a callable function.')
        super().__init__(*layers)


class MetaLinear(nn.Module):
    def __init__(self, in_dim, out_dim, meta_dim, n):
        super(MetaLinear, self).__init__()
        self._in_dim = in_dim
        self._out_dim = out_dim
        self._meta_dims = meta_dim

        self.embeddings = nn.Parameter(torch.Tensor(n, meta_dim))
        self.weight = nn.Parameter(torch.Tensor(meta_dim, in_dim * out_dim))
        self.bias = nn.Parameter(torch.Tensor(out_dim))

        self.reset_parameters()

    def forward(self, x, selects):
        h = torch.mean(self.embeddings[selects], 0).reshape(1, -1)
        _weight = torch.mm(h, self.weight).reshape(self._in_dim, self._out_dim)
        return torch.mm(x, _weight) + self.bias

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.embeddings, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self._out_dim)
            nn.init.uniform_(self.bias, -bound, bound)


class MetaMLP(nn.Module):
    def __init__(self, dims, meta_dims, n=None):
        super(MetaMLP, self).__init__()

        if isinstance(meta_dims, int):
            meta_dims = [meta_dims] * (len(dims) - 1)
        if n is None:
            n = dims[0]

        self._dims = dims
        self._meta_dims = meta_dims
        self.n = n
        self._mlp = nn.ModuleList()
        for i in range(len(self._dims) - 1):
            self._mlp += [MetaLinear(self._dims[i], self._dims[i + 1], self._meta_dims[i], self.n)]

    def forward(self, x, selects):
        for i, l in enumerate(self._mlp):
            if i > 0:
                x = F.leaky_relu(x)
            x = l(x, selects)
        return x


class MetaEstimator(nn.Module):
    def __init__(self, dims, meta_dims, loss_fn=nn.CrossEntropyLoss):
        super(MetaEstimator, self).__init__()
        self._dims = dims
        self._meta_dims = meta_dims
        self._meta_mlp = MetaMLP(self._dims, self._meta_dims)
        self._loss = loss_fn(reduction='mean')

    def forward(self, x, y, selects):
        _x = torch.zeros_like(x)
        _x[:, selects] = x[:, selects]

        _x = self._meta_mlp(_x, selects)
        return self._loss(_x, y), _x


class NormalEstimator(nn.Module):
    def __init__(self, dims, meta_dims=None, loss_fn=nn.CrossEntropyLoss):
        super(NormalEstimator, self).__init__()
        self._dims = dims
        self._meta_dims = meta_dims
        self._mlp = MLP(*self._dims)
        self._loss = loss_fn(reduction='mean')

    def forward(self, x, y, selects=None):
        _x = torch.zeros_like(x)
        _x[:, selects] = x[:, selects]

        _x = self._mlp(_x)
        return self._loss(_x, y), _x


class MetaFirstLayer(nn.Module):

    def __init__(self, max_in_dim, out_dim, k=None, n=None, embedding_dim=None, attn_head=8, attn_layers=2):
        super().__init__()
        self._in_dim = max_in_dim
        self._out_dim = out_dim

        self._k = k
        if n is not None:
            assert n == max_in_dim

        if embedding_dim is None:
            embedding_dim = out_dim
        self.embedding_dim = embedding_dim

        self.base_weights = nn.Embedding(self._in_dim, self._out_dim)
        self.embedding = nn.Embedding(self._in_dim, self.embedding_dim)

        self.attn_list = nn.ModuleList()
        self.layer_norm_list = nn.ModuleList()
        for _ in range(attn_layers):
            self.attn_list.append(nn.MultiheadAttention(self.embedding_dim, attn_head, batch_first=True))
            self.layer_norm_list.append(nn.LayerNorm(self.embedding_dim))

        self.trans = None
        if self.embedding_dim != self._out_dim:
            self.trans = nn.Linear(self.embedding_dim, self._out_dim)

    def forward(self, x, selects):
        bw = self.base_weights(selects)

        change_params = self.embedding(selects)
        for attn, layer_norm in zip(self.attn_list, self.layer_norm_list):
            change_params = change_params + attn(change_params, change_params, change_params)[0]
            change_params = layer_norm(change_params)
        if self.trans is not None:
            change_params = self.trans(change_params)

        return einsum(x, change_params + bw, 'b i, b i o -> b o')


class MetaLinear2(nn.Module):
    def __init__(self, in_dim, out_dim, meta_dim, k, n):
        super(MetaLinear2, self).__init__()
        self._in_dim = in_dim
        self._out_dim = out_dim
        self._meta_dims = meta_dim

        self.embeddings = nn.Embedding(in_dim)
        self.weight = nn.Parameter(torch.Tensor(meta_dim, in_dim * out_dim))
        self.bias = nn.Parameter(torch.Tensor(out_dim))

        self.reset_parameters()

    def forward(self, x, selects):
        h = torch.mean(self.embeddings[selects], 0).reshape(1, -1)
        _weight = torch.mm(h, self.weight).reshape(self._in_dim, self._out_dim)
        return torch.mm(x, _weight) + self.bias

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.embeddings, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self._out_dim)
            nn.init.uniform_(self.bias, -bound, bound)


if __name__ == '__main__':
    x_all = torch.tensor([[1, 2, 3, 4, 5],
                          [6, 7, 8, 9, 10],
                          [1, 2, 3, 4, 5],
                        ])
    select = [[1, 2], [2, 3], [2, 1]]
    selects = torch.tensor(select).long()

    # x = torch.cat([x_i[idxes].reshape(1, -1) for idxes, x_i in zip(select, x_all)]).float()
    x = torch.gather(x_all, 1, selects).float()
    model = MetaFirstLayer(5, 3, 2, embedding_dim=32, attn_head=8)
    self = model
    y = model(x, selects)
    assert torch.all(torch.isclose(y[0], y[2]))

