import os
import util
import copy
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE


class Client(torch.nn.Module):
    def __init__(self, client_model):
        super().__init__()
        self.client_model = client_model
        self.client_side_intermediate = None
        self.grad_from_server = None

    def forward(self, inputs):
        self.client_side_intermediate = self.client_model(inputs)
        #intermediate_to_server = self.client_side_intermediate.detach().requires_grad_()
        #intermediate_to_server = self.client_side_intermediate.requires_grad_()
        return self.client_side_intermediate

    def client_backward(self, grad_from_server):
        #self.grad_from_server = grad_from_server.detach().requires_grad_()
        self.grad_from_server = grad_from_server
        self.client_side_intermediate.backward(self.grad_from_server)

    def train(self):
        self.client_model.train()

    def eval(self):
        self.client_model.eval()

class Server(torch.nn.Module):
    def __init__(self, server_model):
        super().__init__()
        self.server_model = server_model
        self.intermediate_to_server = None
        self.grad_to_client = None

    def forward(self, intermediate_to_server):
        self.intermediate_to_server = intermediate_to_server
        return self.server_model(self.intermediate_to_server)

    def server_backward(self):
        self.grad_to_client = self.intermediate_to_server.grad.requires_grad_()
        #self.grad_to_client = self.intermediate_to_server.grad

        return self.grad_to_client

    def train(self):
        self.server_model.train()

    def eval(self):
        self.server_model.eval()

class SplitNN(torch.nn.Module):
    def __init__(self, client, server, client_optimizer, server_optimizer, client_scheduler, server_scheduler, device, noise = False, dp = False):
        super(SplitNN, self).__init__()
        self.client = client
        self.server = server
        self.client_optimizer = client_optimizer
        self.server_optimizer = server_optimizer
        self.client_scheduler = client_scheduler
        self.server_scheduler = server_scheduler
        self.intermediate_to_server = None
        self.device = device
        self.noise = noise
        self.dp = dp

        if self.noise:
            self._noise = torch.distributions.Laplace(0.0, 4.0)
        if self.dp:
            def convert_layers(model, layer_type_old, layer_type_new, convert_weights = False, num_groups = None):
                for name, module in reversed(model._modules.items()):
                    if len(list(module.children())) > 0:
                        model._modules[name] = convert_layers(module, layer_type_old, layer_type_new, convert_weights)
                    if type(module) == layer_type_old:
                        layer_old = module
                        layer_new = layer_type_new(module.num_features if num_groups is None else num_groups, module.num_features, module.eps, module.affine)
                        if convert_weights:
                            layer_new.weight = layer_old.weight
                            layer_new.bias = layer_old.bias
                        model._modules[name ] = layer_new
                return model
            self.client = convert_layers(self.client, nn.BatchNorm2d, nn.GroupNorm, True, num_groups = None)

            from opacus import PrivacyEngine
            self.privacy_engine = PrivacyEngine(self.client, batch_size = 64, sample_size = 40000, alphas = range(2, 32), noise_multiplier = 3.0, max_grad_norm = 1.0)
            self.privacy_engine.attach(self.client_optimizer)

    def forward(self, inputs):
        self.intermediate_to_server = self.client(inputs)
        if self.noise:
            self.intermediate_to_server = self.intermediate_to_server + self._noise.sample(self.intermediate_to_server.size()).to(self.device)
        outputs = self.server(self.intermediate_to_server)
        return outputs

    def print_intermediate_features(self, inputs, noise = False):
        intermediates = self.client(inputs)
        if self.noise and noise == True:
            intermediates = intermediates + self._noise.sample(intermediates.size()).to(self.device)
        return intermediates

    def backward(self):
        self.client.client_backward(self.server.server_backward())

    def zero_grads(self):
        self.client_optimizer.zero_grad()
        self.server_optimizer.zero_grad()

    def step(self):
        self.client_optimizer.step()
        self.server_optimizer.step()

    def scheduler_step(self):
        self.client_scheduler.step()
        self.server_scheduler.step()

    def train(self):
        self.client.train()
        self.server.train()

    def eval(self):
        self.client.eval()
        self.server.eval()

    def visualize(self, intermediate_features, labels):
        labels = labels.numpy()
        max_pool = nn.AvgPool2d(kernel_size = 7)
        x = intermediate_features
        x = x.view(64, 128*7*7)
        #x = max_pool(intermediate_features)
        #x = x.view(64, 128)
        
        x = x.detach().cpu().numpy()
        tsne = TSNE(n_components = 2, perplexity = 10)
        tsne_ref = tsne.fit_transform(x)
        
        df = pd.DataFrame(tsne_ref)
        df['x'] = tsne_ref[:,0]
        df['y'] = tsne_ref[:,1]
        df['Label'] = labels
        sns.lmplot(x = 'x', y = 'y', data = df, fit_reg = False, legend = True, size = 9, hue = 'Label', scatter_kws = {'s':200, 'alpha':0.5})
        plt.show()

    def load_weights(self):
        #return {'client' : self.client.state_dict(), 'server' : self.server.state_dict()}
        return {'client' : copy.deepcopy(self.client.state_dict()), 'server' : copy.deepcopy(self.server.state_dict())}

    def save_weights(self, opt, acc, epoch, model_wts):
        path = './saved_model/{}/'.format(opt.now)
        util.check_dir(path)
        torch.save(model_wts['client'], os.path.join(path, 'client_{:0>2d}_{:0.4f}.pt'.format(epoch + 1, acc)))
        torch.save(model_wts['server'], os.path.join(path, 'server_{:0>2d}_{:0.4f}.pt'.format(epoch + 1, acc)))


        

