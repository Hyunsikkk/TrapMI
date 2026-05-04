import copy
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

class TVLoss(nn.Module):
    def __init__(self, tv_weight = 1):
        super(TVLoss, self).__init__()
        self.tv_weight = tv_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:,:,1:,:])
        count_w = self._tensor_size(x[:,:,:,1:])
        h_tv = torch.pow((x[:,:,1:,:] - x[:,:,:h_x-1,:]), 2).sum()
        w_tv = torch.pow((x[:,:,:,1:] - x[:,:,:,:w_x-1]), 2).sum()

        return self.tv_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]

class SSIM(nn.Module):
    def __init__(self):
        super(SSIM, self).__init__()
        self.mu_x_pool = nn.AvgPool2d(3, 1)
        self.mu_y_pool = nn.AvgPool2d(3, 1)
        self.sig_x_pool = nn.AvgPool2d(3, 1)
        self.sig_y_pool = nn.AvgPool2d(3, 1)
        self.sig_xy_pool = nn.AvgPool2d(3, 1)

        self.refl = nn.ReflectionPad2d(1)
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, x, y):
        x = self.refl(x)
        y = self.refl(y)

        mu_x = self.mu_x_pool(x)
        mu_y = self.mu_y_pool(y)

        sigma_x  = self.sig_x_pool(x ** 2) - mu_x ** 2
        sigma_y  = self.sig_y_pool(y ** 2) - mu_y ** 2
        sigma_xy = self.sig_xy_pool(x * y) - mu_x * mu_y

        SSIM_n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)

        return torch.mean(torch.clamp((1 - SSIM_n / SSIM_d) / 2, 0, 1))

class TrapMI():
    def run(self, splitnn, input_b, y_b, target_img, device):
        with torch.no_grad():
            if_x = splitnn.print_intermediate_features(input_b)
        t = torch.index_select(target_img, 0, y_b)
        t.requires_grad = True
        optimizer = optim.Adam([t], lr = 0.1)
        t_org = copy.deepcopy(t)

        ssim = SSIM()
        cos = nn.CosineSimilarity(dim = 0, eps = 1e-6)
        loss1_step = []
        loss2_step = []
        loss_step = []
        alpha = 0.8
        beta = 1.0
        epoch = 50

        splitnn.eval()
        for j in range(epoch):
            torch.cuda.empty_cache()
            if_t = splitnn.print_intermediate_features(t)
            loss1 = 1 - F.cosine_similarity(if_x, if_t).abs().mean()
            loss2 = ssim(t, t_org)
            loss = alpha * loss1 + beta * loss2
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            loss1_step.append(loss1.detach().cpu().numpy())
            loss2_step.append(loss2.detach().cpu().numpy())
            loss_step.append(loss.detach().cpu().numpy())

        t = torch.clamp(t, 0, 1)
        result = t

        splitnn.train()
        return result
