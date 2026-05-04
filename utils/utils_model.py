import os
import util
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import seaborn as sns
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def network_param(dataset):
    if dataset == 'mnist':
        return 1, 1, 10
    elif dataset == 'emnist':
        return 1, 1, 26
    elif dataset == 'vggface2':
        return 4, 3, 10
    elif dataset == 'yale':
        return 1, 1, 10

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

def visualize_modified_image(now, epoch, nn, image_org, image_mod, image_tra, image_tar, y, phase):
    image_org = np.transpose(image_org.detach().cpu().numpy(), (0,2,3,1))
    image_mod = np.transpose(image_mod.detach().cpu().numpy(), (0,2,3,1))
    image_tra = np.transpose(image_tra.detach().cpu().numpy(), (0,2,3,1))
    image_tar = np.transpose(torch.index_select(image_tar, 0, y).detach().cpu().numpy(), (0,2,3,1))
    
    for i in range(0, 3, 1):
        fig = plt.figure()
        plt.subplot(1, 4, 1)
        plt.imshow(image_org[i])
        plt.axis('off')
        plt.title('org')

        plt.subplot(1, 4, 2)
        plt.imshow(image_mod[i])
        plt.axis('off')
        plt.title('mod')

        plt.subplot(1, 4, 3)
        plt.imshow(image_tra[i])
        plt.axis('off')
        plt.title('trap')

        plt.subplot(1, 4, 4)
        plt.imshow(image_tar[i])
        plt.axis('off')
        plt.title('target')

        plt.tight_layout()

        save_path = './saved_model/{}/visualization/{}/{}'.format(now, phase, epoch)
        util.check_dir(save_path)
        plt.savefig(os.path.join(save_path, '{}_{}.png'.format(nn, i)))
        plt.close()
        plt.clf()


def visualize_tsne(now, epoch, dataset, batch_size, image_org, image_mod, image_tra, image_tar, real_class, model = None, phase = None):
    if phase == 'tsne_image':
        image_org = image_org.detach().cpu().numpy()
        image_mod = image_mod.detach().cpu().numpy()
        image_tra = image_tra.detach().cpu().numpy()
        image_tar = torch.index_select(image_tar, 0, real_class).detach().cpu().numpy()
        real_class = real_class.detach().cpu().numpy()
        images = np.concatenate((image_org, image_mod, image_tra, image_tar), axis = 0)
        datas = images.reshape(-1, images.shape[1] * images.shape[2] * images.shape[3])

    elif phase == 'tsne_intermediate_feature':
        feature_org = model(image_org).detach().cpu().numpy()
        feature_mod = model(image_mod).detach().cpu().numpy()
        feature_tra = model(image_tra).detach().cpu().numpy()
        feature_tar = model(torch.index_select(image_tar, 0, real_class)).detach().cpu().numpy()
        real_class = real_class.detach().cpu().numpy()
        features = np.concatenate((feature_org, feature_mod, feature_tra, feature_tar), axis = 0)
        datas = features.reshape(-1, features.shape[1] * features.shape[2] * features.shape[3])

    if dataset == 'mnist':
        n_c = 50
        step = batch_size
    elif dataset == 'yale':
        n_c = 50
        step = batch_size

    pca = PCA(n_components = n_c)
    pca_result = pca.fit_transform(datas)

    tsne = TSNE(n_components = 2, verbose = 0, perplexity = 40, n_iter = 300)
    tsne_result = tsne.fit_transform(pca_result)
    df = pd.DataFrame(tsne_result, columns = ['x', 'y'])

    fig = plt.figure(figsize = (32, 20))
    sns.scatterplot(data = df[step * 0 : step * 1], x = 'x', y = 'y', c = real_class, s = 150, marker = '+')
    sns.scatterplot(data = df[step * 1 : step * 2], x = 'x', y = 'y', c = real_class, s = 150, marker = 'X')
    sns.scatterplot(data = df[step * 2 : step * 3], x = 'x', y = 'y', c = real_class, s = 120, marker = 's')
    sns.scatterplot(data = df[step * 3 : step * 4], x = 'x', y = 'y', c = real_class, s = 150, marker = '*')
    plt.title('Visualize T-SNE')
    plt.tight_layout()

    save_path = './saved_model/{}/visualization/{}'.format(now, phase)
    util.check_dir(save_path)
    plt.savefig(os.path.join(save_path, '{}.png'.format(epoch)))
    plt.close()
    plt.clf()
    


