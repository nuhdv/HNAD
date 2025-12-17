import numpy as np
import tqdm
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torch_utility import EarlyStoppingTorch, get_gpu
from dataset import ForecastDataset
import torch.nn.functional as F
import utils_awp as awp
import random
from sklearn.preprocessing import MinMaxScaler
from models import Model, EnhanceModel

def runner(data_train, data_test, seed=2024, **kwargs):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    clf = HNAD(feats=data_test.shape[1], **kwargs)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


class HNAD():
    def __init__(self,
                 window_size=50,
                 batch_size=128,
                 epochs=50,
                 lr=0.0008,
                 feats=1,
                 num_channel=[32, 32, 40],
                 n_classes = 4,
                 top_k = 1,
                 lambda_spectral = 1.0,
                 c1 = 2.0,
                 c2 = 1.0,
                 mu_s = 1000,
                 temperature=10,
                 warmup=30,
                 validation_size=0.2):
        super().__init__()
        self.__anomaly_score = None

        self.cuda = True
        self.device = get_gpu(self.cuda)

        self.window_size = window_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.warmup = min(warmup, epochs)

        self.feats = feats
        self.num_channel = num_channel
        self.n_classes = n_classes
        self.top_k = top_k
        self.lr = lr
        self.lambda_spectral = lambda_spectral
        self.c1 = c1
        self.c2 = c2
        self.mu_s = mu_s
        self.temperature = temperature
        self.validation_size = validation_size

        self.model = Model(n_features=feats, num_channel=num_channel, n_classes=n_classes, device=self.device).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.75)
        self.loss = nn.MSELoss()
        self.save_path = None
        self.warmup_early_stopping = EarlyStoppingTorch(save_path=self.save_path, patience=3)
        self.early_stopping = EarlyStoppingTorch(save_path=self.save_path, patience=3)

    def fit(self, data):
        tsTrain = data[:int((1 - self.validation_size) * len(data))]
        tsValid = data[int((1 - self.validation_size) * len(data)):]

        train_loader = DataLoader(
            ForecastDataset(tsTrain, window_size=self.window_size, pred_len=1),
            batch_size=self.batch_size,
            shuffle=True)

        valid_loader = DataLoader(
            ForecastDataset(tsValid, window_size=self.window_size, pred_len=1),
            batch_size=self.batch_size,
            shuffle=False)

        epoch = 1
        while epoch <= self.epochs:
            self.model.train(mode=True)
            avg_loss = 0

            proxy = EnhanceModel(self.num_channel[-1], self.num_channel[-1]).to(self.device)
            proxy_optim = optim.Adam(proxy.parameters(), lr=self.lr)

            loop = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), leave=True)
            for idx, (x, target) in loop:
                x = x.to(self.device)
                target = target.to(self.device)
                b, l, c = x.shape
                x1 = x.view(b, c, l)
                x1 = self.model.conv_layers(x1)
                or_rep = self.model.fc(x1)
                rep = self.model.mapping_head(or_rep)
                gamma = self.model.router(rep)

                logits = self.model.softmax(gamma)
                top_logits, top_indices = logits.topk(min(self.top_k, self.n_classes), dim=1)
                top_k_logits = top_logits[:, :self.top_k]
                top_k_indices = top_indices[:, :self.top_k]
                top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)

                zeros = torch.zeros_like(logits, requires_grad=True)
                gates = zeros.scatter(1, top_k_indices, top_k_gates)
                dispatcher = SparseDispatcher(self.n_classes, gates)

                expert_inputs = dispatcher.dispatch(rep)
                expert_outputs = [self.model.experts[i](expert_inputs[i]) for i in range(self.n_classes)]
                pre_output = dispatcher.combine(expert_outputs)
                final_output = torch.squeeze(pre_output, dim=-2)
                pre_loss = self.loss(final_output, torch.squeeze(target, dim=-2))

                if epoch > self.warmup:
                    lamb = torch.Tensor([1e-1, 1e-2, 1e-3, 1e-4])[torch.randperm(4)][0]
                    classes = torch.argmax(gamma, dim=-1)
                    self.model.enhance.load_state_dict(self.model.mapping_head.state_dict())
                    proxy.load_state_dict(self.model.enhance.state_dict())
                    proxy.train()
                    scale = torch.Tensor([1]).cuda().requires_grad_()
                    en_gamma = self.model.router(proxy(or_rep)) * scale

                    c_loss = F.cross_entropy(en_gamma, classes)
                    c_sur = torch.sum(torch.autograd.grad(c_loss, [scale], create_graph=True)[0] ** 2)
                    proxy_optim.zero_grad()
                    c_sur.backward(retain_graph=True)

                    torch.nn.utils.clip_grad_norm_(self.model.enhance.parameters(), 1)
                    proxy_optim.step()
                    if epoch == self.warmup + 1 and idx == 0:
                        diff = awp.diff_in_weights(self.model.enhance, proxy)
                    else:
                        diff = awp.average_diff(diff, awp.diff_in_weights(self.model.enhance, proxy), beta=.6)

                    awp.add_into_weights(self.model.enhance, diff, coeff=lamb)

                if epoch > self.warmup:
                    classes = torch.argmax(gamma, dim=-1)
                    final_en_rep = self.model.enhance(or_rep)
                    s_loss, s_loss_dic = self.model.spectral_loss(rep, final_en_rep, classes, c1=self.c1, c2=self.c2, mu_s=self.mu_s)
                    loss = self.lambda_spectral * s_loss + pre_loss
                else:
                    loss = pre_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.mapping_head.parameters(), 1)
                self.optimizer.step()

                avg_loss += loss.cpu().item()
                loop.set_description(f'Training Epoch [{epoch}/{self.epochs}]')
                loop.set_postfix(loss=loss.item(), avg_loss=avg_loss / (idx + 1))

            self.model.eval()
            avg_loss = 0
            loop = tqdm.tqdm(enumerate(valid_loader), total=len(valid_loader), leave=True)
            with torch.no_grad():
                for idx, (x, target) in loop:
                    x= x.to(self.device)
                    target = target.to(self.device)
                    b, l, c = x.shape
                    x1 = x.view(b, c, l)
                    x1 = self.model.conv_layers(x1)
                    or_rep = self.model.fc(x1)
                    rep = self.model.mapping_head(or_rep)
                    gamma = self.model.router(rep)
                    logits = self.model.softmax(gamma)

                    top_logits, top_indices = logits.topk(min(self.top_k, self.n_classes), dim=1)
                    top_k_logits = top_logits[:, :self.top_k]
                    top_k_indices = top_indices[:, :self.top_k]
                    top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)  # normalization

                    zeros = torch.zeros_like(logits)
                    gates = zeros.scatter(1, top_k_indices, top_k_gates)
                    dispatcher = SparseDispatcher(self.n_classes, gates)
                    expert_inputs = dispatcher.dispatch(rep)
                    expert_outputs = [self.model.experts[i](expert_inputs[i]) for i in range(self.n_classes)]
                    pre_output = dispatcher.combine(expert_outputs)
                    final_output = torch.squeeze(pre_output, dim=-2)

                    pre_loss = self.loss(final_output, torch.squeeze(target, dim=-2))

                    if epoch > self.warmup:
                        classes = torch.argmax(gamma, dim=-1)
                        final_en_rep = self.model.enhance(or_rep)

                        s_loss, s_loss_dic = self.model.spectral_loss(rep, final_en_rep, classes, c1=self.c1, c2=self.c2, mu_s=self.mu_s)
                        loss = self.lambda_spectral * s_loss + pre_loss
                    else:
                        loss = pre_loss

                    avg_loss += loss.cpu().item()
                    loop.set_description(f'Validation Epoch [{epoch}/{self.epochs}]')
                    loop.set_postfix(loss=loss.item(), avg_loss=avg_loss / (idx + 1))

            valid_loss = avg_loss / max(len(valid_loader), 1)
            self.scheduler.step()

            if epoch <= self.warmup:
                self.warmup_early_stopping(valid_loss, self.model)
            else:
                self.early_stopping(valid_loss, self.model)
            if self.warmup_early_stopping.early_stop and epoch < self.warmup:
                print("   Warmup Early stopping<<<")
                epoch = self.warmup
            elif self.early_stopping.early_stop or epoch == self.epochs:
                if self.early_stopping.early_stop:
                    print("   Early stopping<<<")
                break
            epoch += 1

    def decision_function(self, data):
        test_loader = DataLoader(
            ForecastDataset(data, window_size=self.window_size, pred_len=1),
            batch_size=self.batch_size,
            shuffle=False
        )
        self.model.eval()
        scores = []
        loop = tqdm.tqdm(enumerate(test_loader), total=len(test_loader), leave=True)
        with torch.no_grad():
            for idx, (x, target) in loop:
                x = x.to(self.device)
                target = target.to(self.device)
                b, l, c = x.shape
                x1 = x.view(b, c, l)
                x1 = self.model.conv_layers(x1)
                or_rep = self.model.fc(x1)
                rep = self.model.mapping_head(or_rep)
                gamma = self.model.router(rep)

                logits = self.model.softmax(gamma / self.temperature)
                top_logits, top_indices = logits.topk(min(self.top_k, self.n_classes), dim=1)
                top_k_logits = top_logits[:, :self.top_k]
                top_k_indices = top_indices[:, :self.top_k]
                top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)  # normalization

                zeros = torch.zeros_like(logits)
                gates = zeros.scatter(1, top_k_indices, top_k_gates)
                dispatcher = SparseDispatcher(self.n_classes, gates)
                expert_inputs = dispatcher.dispatch(rep)
                expert_outputs = [self.model.experts[i](expert_inputs[i]) for i in range(self.n_classes)]
                pre_output = dispatcher.combine(expert_outputs)
                final_output = torch.squeeze(pre_output, dim=-2)

                mse = torch.sub(final_output, torch.squeeze(target, dim=-2)).pow(2)
                probability = 1.0 / torch.max(logits.data.cpu(), dim=1).values
                scores.append(mse.mean(1).cpu() * probability)

                loop.set_description(f'Testing: ')

        scores = torch.cat(scores, dim=0)
        scores = scores.numpy()
        if scores.ndim == 2:
            scores = np.mean(scores, axis=1)

        if scores.shape[0] < len(data):
            padded_decision_scores_ = np.zeros(len(data))
            padded_decision_scores_[: self.window_size] = scores[0]
            padded_decision_scores_[self.window_size: ] = scores

        self.__anomaly_score = padded_decision_scores_
        return padded_decision_scores_

class SparseDispatcher(object):

    def __init__(self, num_experts, gates):
        """Create a SparseDispatcher."""

        self._gates = gates
        self._num_experts = num_experts
        # sort experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        # drop indices
        _, self._expert_index = sorted_experts.split(1, dim=1)
        # get according batch index for each expert
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        # calculate num samples that each expert gets
        self._part_sizes = (gates > 0).sum(0).tolist()
        # expand gates to match with self._batch_index
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out, multiply_by_gates=True):
        stitched = torch.cat(expert_out, 0)
        if multiply_by_gates:
            stitched = torch.einsum('i...,ij->i...', stitched, self._nonzero_gates)

        shape = list(expert_out[-1].shape)
        shape[0] = self._gates.size(0)
        zeros = torch.zeros(*shape, requires_grad=True,
                            device=stitched.device)
        # combine samples that have been processed by the same k experts
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        return combined

    def expert_to_gates(self):
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)