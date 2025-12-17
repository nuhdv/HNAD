import math
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self,
                 n_features,
                 num_channel=[32, 32, 40],
                 kernel_size=3,
                 stride=1,
                 n_classes=4,
                 dropout_rate=0.25,
                 hidden_activation='relu',
                 device='cpu'):
        # initialize the super class
        super(Model, self).__init__()

        # save the default values
        self.n_features = n_features
        self.dropout_rate = dropout_rate
        self.hidden_activation = hidden_activation
        self.kernel_size = kernel_size
        self.stride = stride
        self.num_channel = num_channel
        self.device = device
        self.n_classes = n_classes
        self.softplus = nn.Softplus()
        # get the object for the activations functions
        self.activation = get_activation_by_name(hidden_activation)

        # initialize encoder and decoder as a sequential
        self.conv_layers = nn.Sequential()
        prev_channels = self.n_features

        for idx, out_channels in enumerate(self.num_channel[:-1]):
            self.conv_layers.add_module(
                "conv" + str(idx),
                torch.nn.Conv1d(prev_channels, self.num_channel[idx + 1],
                                self.kernel_size, self.stride))
            self.conv_layers.add_module(self.hidden_activation + str(idx),
                                        self.activation)
            self.conv_layers.add_module("pool" + str(idx), nn.MaxPool1d(kernel_size=2))
            prev_channels = out_channels

        self.fc = nn.Sequential(
            AdaptiveConcatPool1d(),
            torch.nn.Flatten(),
            torch.nn.Linear(2 * self.num_channel[-1], self.num_channel[-1]),
            torch.nn.ReLU()
        )

        self.experts = nn.ModuleList(
            [nn.Sequential(
                torch.nn.Dropout(dropout_rate),
                torch.nn.Linear(self.num_channel[-1], self.n_features)
            ) for _ in range(self.n_classes)])

        self.fc_pre = nn.Sequential(
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(self.num_channel[-1], self.n_features)
        )

        self.mapping_head = EnhanceModel(self.num_channel[-1], self.num_channel[-1])
        self.enhance = EnhanceModel(self.num_channel[-1], self.num_channel[-1])

        self.router = nn.Linear(self.num_channel[-1], self.n_classes, bias=False)

        self.softmax = nn.Softmax(1)

    def spectral_loss(self, z1, z2, target, c1, c2, mu_s=1000):
        device = z1.device
        bsz_l = len(z1)

        mat_ll = torch.matmul(z1, z2.T)

        mat_ll_s2 = mat_ll ** 2 * (1 - torch.diag(torch.ones(bsz_l)).to(device))

        target_ = target.contiguous().view(-1, 1)
        pos_labeled_mask = torch.eq(target_, target_.T).to(device)
        cls_sample_count = pos_labeled_mask.sum(1)

        loss1 = - c1 * torch.sum((mat_ll * pos_labeled_mask) / cls_sample_count ** 2)

        loss2 = c2 * torch.sum(mat_ll_s2 / (cls_sample_count[:, None] * cls_sample_count[None, :]))

        return (loss1 + loss2) / mu_s, {"loss1": loss1 / mu_s, "loss2": loss2 / mu_s}

def get_activation_by_name(name):
    activations = {
        'relu': nn.ReLU(),
        'sigmoid': nn.Sigmoid(),
        'tanh': nn.Tanh(),
        'leakyrelu':nn.LeakyReLU()
    }

    if name in activations.keys():
        return activations[name]

    else:
        raise ValueError(name, "is not a valid activation function")

class AdaptiveConcatPool1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.ap = torch.nn.AdaptiveAvgPool1d(1)
        self.mp = torch.nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        return torch.cat([self.ap(x), self.mp(x)], 1)

class EnhanceModel(nn.Module):
    def __init__(self, in_features, out_features):
        super(EnhanceModel, self).__init__()

        self.param_matrix = nn.Parameter(torch.empty(out_features, in_features))
        torch.nn.init.kaiming_uniform_(self.param_matrix, a=math.sqrt(5))
    def forward(self, x):
        return torch.matmul(x, self.param_matrix.t())