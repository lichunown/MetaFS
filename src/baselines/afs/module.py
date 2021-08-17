import torch.nn as nn
import torch


class AFSEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, strict=True):
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.strict = strict

        super(AFSEncoder, self).__init__()
        self.embedding = nn.Linear(input_dim, embedding_dim)

        self.attentions = []
        for i in range(input_dim):
            att_layer = nn.Linear(embedding_dim, 2)
            self.add_module(f'att_layer_{i}', att_layer)
            self.attentions.append(att_layer)

    def forward(self, x):
        e = torch.tanh(self.embedding(x))

        if self.strict:
            attention_out_list = []
            for i in range(self.input_dim):
                attention_out = self.attentions[i](e).sum(0).softmax(0)
                attention_out = attention_out[1]
                attention_out_list.append(attention_out)
            A = torch.stack(attention_out_list).expand(x.shape[0], self.input_dim)

        else:
            attention_out_list = []
            for i in range(self.input_dim):
                attention_out = torch.softmax(self.attentions[i](e), -1)
                attention_out = attention_out[:, 1].reshape(-1, 1)
                attention_out_list.append(attention_out)
            A = torch.stack(attention_out_list, 1)

        return A


class AFSModule(nn.Module):
    def __init__(self, encoder: AFSEncoder, learner: nn.Module):
        super(AFSModule, self).__init__()
        self.encoder = encoder
        self.learner = learner

    def forward(self, x):
        A = self.encoder(x)
        G = A * x
        return self.learner(G)
