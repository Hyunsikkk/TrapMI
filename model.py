from models.basicnet import *
from models.resnet import *
from models.vggnet import *
from models.attacker import *
from solution.loss import *
from solution.trapmi import TrapMI
from solution.autogenerator import AutoGenerator
from tqdm import tqdm
from torch.optim import lr_scheduler
from split_neural_network.splitnn import Client, Server, SplitNN

import os
import cv2
import util
import copy
import time
import torch
import torchsummary
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

class modelloader():
    def __init__(self, opt):
        torch.backends.cudnn.deteministic = True
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if opt.dataset == 'mnist':
            intermediate_row = 0
        elif opt.dataset == 'yale':
            intermediate_row = 1

        if opt.model_name == 'basicnet':
            first_model = BasicFirstNet(opt).model
            second_model = BasicSecondNet(opt).model
            intermediate_size = [[[64, 14], [128, 7], [256, 3]],
                                [[64, 32], [128, 16], [256, 8]]]

        elif opt.model_name == 'resnet':
            first_model = ResFirstNet(opt, BasicBlock).model
            second_model = ResSecondNet(opt, BasicBlock).model
            intermediate_size = [[[64, 7], [128, 4], [256, 2]],
                                [[64, 16], [128, 8], [256, 4]]]

        elif opt.model_name == 'vgg':
            layer_num = 10 if opt.dataset == 'yale' else 11
            first_model = VGGFirstNet(opt, 11).model
            second_model = VGGSecondNet(opt, 11).model
            intermediate_size = [[[64, 14], [256, 3], [512, 1]],
                                [[64, 32], [256, 8], [512, 4]]]

        print(('-' * 25) + ("Client's Model Architecture") + ('-' * 25))
        torchsummary.summary(first_model, (opt.input_nc, opt.img_size, opt.img_size), device = 'cpu')

        print(('-' * 25) + ("Server's Model Architecture") + ('-' * 25))
        inter_shape = intermediate_size[intermediate_row][opt.split_point - 1]
        torchsummary.summary(second_model, (inter_shape[0], inter_shape[1], inter_shape[1]), device = 'cpu')

        first_model.to(self.device)
        second_model.to(self.device)
        self.first_optim = optim.Adam(first_model.parameters(), lr = 0.005)
        self.second_optim = optim.Adam(second_model.parameters(), lr = 0.005)
        self.first_scheduler = lr_scheduler.StepLR(self.first_optim, step_size = 10, gamma = 0.8)
        self.second_scheduler = lr_scheduler.StepLR(self.second_optim, step_size = 10, gamma = 0.8)
        
        self.client = Client(first_model)
        self.server = Server(second_model)
        if opt.defense_name == 'Noise':
            self.splitnn = SplitNN(self.client, self.server, self.first_optim, self.second_optim, self.first_scheduler, self.second_scheduler, self.device, noise = True, dp = False)
        elif opt.defense_name == 'DP':
            self.splitnn = SplitNN(self.client, self.server, self.first_optim, self.second_optim, self.first_scheduler, self.second_scheduler, self.device, noise = False, dp = True)
        else:
            self.splitnn = SplitNN(self.client, self.server, self.first_optim, self.second_optim, self.first_scheduler, self.second_scheduler, self.device, noise = False, dp = False)

class modeltrainer():
    def __init__(self, opt, splitnn, train_img, train_lbl, test_img, test_lbl, target_img):
        torch.manual_seed(1115)
        torch.cuda.manual_seed(1115)
        torch.cuda.manual_seed_all(1115)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.opt = opt
        self.splitnn = splitnn
        self.train_img = train_img
        self.train_lbl = train_lbl
        self.test_img = test_img
        self.test_lbl = test_lbl

        if self.opt.defense_name == 'NoPeekNN':
            self.criterion = NoPeekLoss()
            self.criterion_test = NoPeekLoss(dcor_weighting = 1.0)
        else:
            self.criterion = nn.CrossEntropyLoss()

        if self.opt.trapmi_train:
            self.AG = AutoGenerator(self.opt, self.splitnn, self.device)
            self.target_img = torch.tensor(target_img, dtype = torch.float32).to(self.device)
        
        self.train()

    def train(self):
        best_acc = 0.0
        best_loss = float('inf')
        best_model_wts = None
        
        for epoch in range(self.opt.num_epochs):
            epoch_loss = 0
            epoch_loss_c = 0
            epoch_loss_d = 0
            epoch_acc = 0
            epoch_len = 0

            print(('-' * 25) + ('Epoch {0:0>3}'.format(epoch + 1)) + ('-' * 25))
            
            self.splitnn.train()
            for i in tqdm(range(0, self.train_lbl.shape[0], self.opt.batch_size)):
                #import GPUtil
                #GPUtil.showUtilization()
                self.splitnn.zero_grads()
                torch.cuda.empty_cache()
                input_b = self.train_img[i : min(i + self.opt.batch_size, self.train_img.shape[0]), :]
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = self.train_lbl[i : min(i + self.opt.batch_size, self.train_lbl.shape[0])]
                y_b = torch.tensor(y_b, dtype = torch.long).to(self.device)

                if self.opt.trapmi_train:
                    modified_b = TrapMI().run(self.splitnn, input_b, y_b, self.target_img, self.device)
                    output_b = self.splitnn(modified_b)
                else:
                    modified_b = None
                    intermediate_b = self.splitnn.print_intermediate_features(input_b)
                    output_b = self.splitnn(input_b)

                self.splitnn.intermediate_to_server.retain_grad()
                if self.opt.defense_name == 'NoPeekNN':
                    loss_c, loss_d = self.criterion(input_b, intermediate_b, output_b, y_b)
                    loss = loss_c + loss_d
                    loss_c_test, loss_d_test = self.criterion_test(input_b, intermediate_b, output_b, y_b)

                    epoch_loss_c = loss_c_test.item() / len(y_b)
                    epoch_loss_d = loss_d_test.item() / len(y_b)
                else:
                    loss = self.criterion(output_b, y_b) 

                loss.backward(retain_graph = True)
                epoch_loss += loss.item() / len(y_b)

                batch_acc = torch.sum(torch.argmax(output_b, 1) == y_b).detach().cpu().numpy()
                epoch_acc += batch_acc
                epoch_len += len(y_b)

                self.splitnn.backward()
                self.splitnn.step()
                del input_b, modified_b, y_b, output_b, loss
            
            epoch_loss /= 1.0 * epoch_len
            #epoch_loss_c /= 1.0 * epoch_len
            #epoch_loss_d /= 1.0 * epoch_len
            epoch_acc /= 1.0 * epoch_len
            self.splitnn.scheduler_step()

            print('Train Loss : {%0.4f} Train C : {%0.4f} Train D : {%0.4f} Train Acc : {%0.2f%%}' % (epoch_loss, epoch_loss_c, epoch_loss_d, epoch_acc * 100))
            
            self.splitnn.eval()

            if (epoch == self.opt.num_epochs - 1) and (self.opt.trapmi_train == True):
                for ep in tqdm(range(self.opt.ag_epoch)):
                    nn = 1
                    self.AG.set_loss_calculation(ep)
                    for i in range(0, self.train_lbl.shape[0], self.opt.batch_size):
                        self.splitnn.zero_grads()
                        torch.cuda.empty_cache()
                        input_b = self.train_img[i : min(i + self.opt.batch_size, self.train_img.shape[0]), :]
                        if np.shape(input_b)[0] != self.opt.batch_size:
                            break
                        input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                        y_b = self.train_lbl[i : min(i + self.opt.batch_size, self.train_lbl.shape[0])]
                        y_b = torch.tensor(y_b, dtype = torch.long).to(self.device)

                        trapmi_b = TrapMI().run(self.splitnn, input_b, y_b, self.target_img, self.device)

                        self.AG.set_input(input_b, trapmi_b, y_b)
                        self.AG.optimize_parameters()

                        with torch.no_grad():
                            modified_b = self.AG.G(input_b)
                            util.visualize_modified_image(self.opt.now, ep, nn, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), phase = 'train')
                            nn += 1

                    self.AG.print_loss_calculation()
                    self.AG.scheduler_G.step()
                    self.AG.scheduler_D.step()

            epoch_loss = 0
            epoch_loss_c = 0
            epoch_loss_d = 0
            epoch_acc = 0
            epoch_len = 0
            nn = 1
            for i in range(0, self.test_lbl.shape[0], self.opt.batch_size):
                self.splitnn.zero_grads()
                torch.cuda.empty_cache()
                input_b = self.test_img[i : min(i + self.opt.batch_size, self.test_img.shape[0]), :]
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = self.test_lbl[i : min(i + self.opt.batch_size, self.test_lbl.shape[0])]
                y_b = torch.tensor(y_b, dtype = torch.long).to(self.device)
                
                if (epoch == self.opt.num_epochs - 1) and (self.opt.trapmi_train == True):
                    trapmi_b = TrapMI().run(self.splitnn, input_b, y_b, self.target_img, self.device)
                    modified_b = self.AG.G(input_b)
                    util.visualize_modified_image(self.opt.now, epoch, nn, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), phase = 'test')
                    nn += 1
                    if nn == 2:
                        util.visualize_tsne(self.opt.now, ep, self.opt.dataset, self.opt.batch_size, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), phase = 'tsne_image')
                        util.visualize_tsne(self.opt.now, ep, self.opt.dataset, self.opt.batch_size, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), self.splitnn.client, phase = 'tsne_intermediate_feature')
                elif self.opt.trapmi_train == True:
                    modified_b = TrapMI().run(self.splitnn, input_b, y_b, self.target_img, self.device)
                else:
                    intermediate_b = self.splitnn.print_intermediate_features(input_b)
                    modified_b = input_b

                with torch.no_grad():
                    output_b = self.splitnn(modified_b)
                    if self.opt.defense_name == 'NoPeekNN':
                        loss_c, loss_d = self.criterion(input_b, intermediate_b, output_b, y_b)
                        loss_c_test, loss_d_test = self.criterion_test(input_b, intermediate_b, output_b, y_b)
                        loss = loss_c + loss_d
                        epoch_loss_c += loss_c_test.item() / len(y_b)
                        epoch_loss_d += loss_d_test.item() / len(y_b)
                    else:
                        loss = self.criterion(output_b, y_b)

                    epoch_loss += loss.item() / len(y_b)
                    batch_acc = torch.sum(torch.argmax(output_b, 1) == y_b).detach().cpu().numpy()
                    epoch_acc += batch_acc
                    epoch_len += len(y_b)
            
            epoch_loss /= 1.0 * epoch_len
            #epoch_loss_c /= 1.0 * epoch_len
            #epoch_loss_d /= 1.0 * epoch_len
            epoch_acc /= 1.0 * epoch_len
            print('Test  Loss : {%0.4f} Test C : {%0.4f} Test D : {%0.4f} Test  Acc : {%0.2f%%}' % (epoch_loss, epoch_loss_c, epoch_loss_d, epoch_acc * 100))

            if self.opt.defense_name == 'NoPeekNN':
                if epoch_loss <= best_loss:
                    print('After Best Loss : {%0.4f}' % (epoch_loss))
                    best_loss = epoch_loss
                    best_acc = epoch_acc
                    best_model_wts = self.splitnn.load_weights()
                    #self.splitnn.save_weights(self.opt, epoch_acc, epoch, self.splitnn.load_weights())
            else:
                if epoch_acc >= best_acc:
                    print('After Best Acc : {%0.2f%%}' % (epoch_acc * 100))
                    best_loss = epoch_loss
                    best_acc = epoch_acc
                    best_model_wts = self.splitnn.load_weights()
                    #self.splitnn.save_weights(self.opt, epoch_acc, epoch, self.splitnn.load_weights())

        if self.opt.trapmi_train:
            self.AG.save_weights(self.opt, epoch_acc)
            self.splitnn.save_weights(self.opt, epoch_acc, -1, self.splitnn.load_weights())

        else:
            self.splitnn.save_weights(self.opt, best_acc, -1, best_model_wts)
    
        print('Final Best Acc : {%0.4f}    Final Best Loss : {%0.4f}' % (best_acc, best_loss))

class modeltester():
    def __init__(self, opt, splitnn, train_img, train_lbl, test_img, test_lbl, target_img, saved_time, saved_epoch, saved_acc):
        torch.manual_seed(1115)
        torch.cuda.manual_seed(1115)
        torch.cuda.manual_seed_all(1115)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.opt = opt
        self.splitnn = splitnn
        self.train_img = train_img
        self.train_lbl = train_lbl
        self.test_img = test_img
        self.test_lbl = test_lbl
        self.target_img = torch.tensor(target_img, dtype = torch.float32).to(self.device)
        self.saved_time = saved_time
        self.saved_epoch = saved_epoch
        self.saved_acc = saved_acc
        self.criterion = nn.CrossEntropyLoss()
        self.load_weights()
        
        self.one_to_one_correspondence()

        if self.opt.trapmi_train:
            self.AG = AutoGenerator(self.opt, self.splitnn, self.device)
            self.train_TrapMI()

    def load_weights(self):
        client_path = './saved_model/{}/client_{:0>2d}_{:0.4f}.pt'.format(self.saved_time, self.saved_epoch, self.saved_acc)
        server_path = './saved_model/{}/server_{:0>2d}_{:0.4f}.pt'.format(self.saved_time, self.saved_epoch, self.saved_acc)
        self.splitnn.client.load_state_dict(torch.load(client_path))
        self.splitnn.server.load_state_dict(torch.load(server_path))
        self.splitnn.eval()


    def train_TrapMI(self):
        best_acc = 0.0
        for ep in range(self.opt.ag_epoch):
            '''
            index = np.random.choice(len(self.train_lbl_org), len(self.train_lbl_org), replace = False)
            self.train_img = self.train_img_org[index]
            self.train_lbl = self.train_lbl_org[index]
            '''

            print(('-' * 25) + ('Epoch {0:0>3}'.format(ep)) + ('-' * 25))
            nn = 1
            self.AG.set_loss_calculation(ep)

            for i in range(0, self.train_lbl.shape[0], self.opt.batch_size):
                #import GPUtil
                #GPUtil.showUtilization()
                self.splitnn.zero_grads()
                torch.cuda.empty_cache()
                input_b = self.train_img[i : min(i + self.opt.batch_size, self.train_img.shape[0]), :]
                if np.shape(input_b)[0] != self.opt.batch_size:
                    break
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = self.train_lbl[i : min(i + self.opt.batch_size, self.train_lbl.shape[0])]
                y_b = torch.tensor(y_b, dtype = torch.long).to(self.device)

                trapmi_b = TrapMI().run(self.splitnn, input_b, y_b, self.target_img, self.device)

                self.AG.set_input(input_b, trapmi_b, y_b)
                self.AG.optimize_parameters()

                with torch.no_grad():
                    modified_b = self.AG.G(input_b)
                    #util.visualize_modified_image(self.opt.now, ep, nn, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), phase = 'train')
                    nn += 1
                del input_b, y_b, trapmi_b

            self.AG.print_loss_calculation()
            self.AG.scheduler_G.step()
            self.AG.scheduler_D.step()
            
            epoch_loss = 0.0
            epoch_acc = 0.0
            epoch_len = 0
            nn = 1
            
            for i in range(0, self.test_lbl.shape[0], self.opt.batch_size):
                self.splitnn.zero_grads()
                torch.cuda.empty_cache()
                input_b = self.test_img[i : min(i + self.opt.batch_size, self.test_img.shape[0]), :]
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = self.test_lbl[i : min(i + self.opt.batch_size, self.test_lbl.shape[0])]
                y_b = torch.tensor(y_b, dtype = torch.long).to(self.device)

                trapmi_b = TrapMI().run(self.splitnn, input_b, y_b, self.target_img, self.device)

                with torch.no_grad():
                    modified_b = self.AG.G(input_b)
                    #util.visualize_modified_image(self.opt.now, ep, nn, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), phase = 'test')
                    nn += 1
                    
                    # visualize T-SNE using spatial image
                    '''
                    if nn == 2:
                        util.visualize_tsne(self.opt.now, ep, self.opt.dataset, self.opt.batch_size, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), phase = 'tsne_image')

                    if nn == 2:
                        util.visualize_tsne(self.opt.now, ep, self.opt.dataset, self.opt.batch_size, input_b.clone(), modified_b.clone(), trapmi_b.clone(), self.target_img, y_b.clone(), self.splitnn.client, phase = 'tsne_intermediate_feature')
                    '''
                    output_b = self.splitnn(modified_b)
                    loss = self.criterion(output_b, y_b)
                    epoch_loss += loss.item() / len(y_b)

                    batch_acc = torch.sum(torch.argmax(output_b, 1) == y_b).detach().cpu().numpy()
                    epoch_acc += batch_acc
                    epoch_len += len(y_b)

            epoch_acc /= (1.0 * epoch_len)
            print('Test Loss : {%0.4f}  Test Acc : {%0.2f%%}' % (epoch_loss, epoch_acc * 100))
            if epoch_acc >= best_acc:
                print('After Best Acc : {%0.2f%%}' % (epoch_acc * 100))
                best_acc = epoch_acc
        self.AG.save_weights(self.opt, best_acc)

    def test_basicnet(self):
        epoch_acc = 0
        epoch_len = 0
        for i in range(0, self.test_lbl.shape[0], self.opt.batch_size):
            with torch.no_grad():
                torch.cuda.empty_cache()
                input_b = self.test_img[i : min(i + self.opt.batch_size, self.test_img.shape[0]), :]
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = self.test_lbl[i : min(i + self.opt.batch_size, self.test_lbl.shape[0])]
                y_b = torch.tensor(y_b, dtype = torch.long).to(self.device)

                output_b = self.splitnn(input_b)
                batch_acc = torch.sum(torch.argmax(output_b, 1) == y_b).detach().cpu().numpy()
                epoch_acc += batch_acc
                epoch_len += len(y_b)

        epoch_acc /= 1.0 * epoch_len
        print('Test  Acc : {%0.2f%%}' % (epoch_acc * 100))
