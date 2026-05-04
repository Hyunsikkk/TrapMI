from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.functional import structural_similarity_index_measure as ssim
from torchprofile import profile_macs
from models.attacker import *
from solution.trapmi import *
from torch.optim import lr_scheduler
from solution.autogenerator import AutoGenerator
from scipy import stats
from tqdm import tqdm

import os
import util
import copy
import time
import torch
import torchsummary
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms.functional as fn
import numpy as np
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore", message='No handlers found: "aten::leaky_relu_". Skipped.')

class attackloader():
    def __init__(self, opt):
        torch.backends.cudnn.deteministic = True
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.opt = opt

        if self.opt.dataset == 'mnist':
            row = 0 if self.opt.model_name is 'basicnet' else 1 if self.opt.model_name is 'resnet' else 2 if self.opt.model_name is 'vgg' else None
            intermediate_size = [[[64, 38], [128, 35], [256, 35]],
                                [[64, 31], [128, 32], [256, 34]],
                                [[64, 38], [256, 35], [512, 37]]]
            self.attacker_model = basicattacker(intermediate_size[row][self.opt.split_point - 1], self.opt.img_size)

        elif self.opt.dataset == 'yale':
            row = 0 if self.opt.model_name is 'basicnet' else 1 if self.opt.model_name is 'resnet' else None
            intermediate_size = [[[64, 74], [128, 65], [256, 64]],
                                [[64, 58], [128, 57], [256, 60]]]
            self.attacker_model = deepattacker(intermediate_size[row][self.opt.split_point - 1], self.opt.img_size)
        else:
            raise NotImplementedError('Attack model name [%s] is not recognized' % self.opt.attack_model)
        
        init_net(self.attacker_model, 'normal', 0.02)
        print(('-' * 25) + ("Attacker's Model Architecture") + ('-' * 25))

    def targetloader(self, splitnn, saved_time, saved_epoch, saved_acc):
        client_path = './saved_model/{}/client_{:0>2}_{:0.4f}.pt'.format(saved_time, saved_epoch, saved_acc)
        server_path = './saved_model/{}/server_{:0>2}_{:0.4f}.pt'.format(saved_time, saved_epoch, saved_acc)
        splitnn.client.load_state_dict(torch.load(client_path))
        splitnn.server.load_state_dict(torch.load(server_path))
        splitnn.eval()

        AG = None
        if self.opt.defense_name == 'TrapMI':
            AG = AutoGenerator(self.opt, splitnn, self.device).G
            AG = self.autogeneratorloader(AG, saved_time, saved_acc)

        return splitnn, AG

    def autogeneratorloader(self, AG, saved_time, saved_acc):
        G_path = './saved_model/{}/G_{:.4f}.pt'.format(saved_time, saved_acc)
        AG.load_state_dict(torch.load(G_path))
        for name, child in AG.named_children():
            for param in child.parameters():
                param.requires_grad = False

        return AG

class attacktrainer():
    def __init__(self, opt, AG, attacker_model, splitnn, attack_img):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.opt = opt
        self.AG = AG
        self.attacker_model = attacker_model.to(self.device)
        self.splitnn = splitnn.to(self.device)
        data_split_num = 15000 if self.opt.dataset is 'mnist' else 490
        self.attack_train_img = attack_img[:data_split_num]
        self.attack_test_img = attack_img[data_split_num:] if self.opt.dataset is 'mnist' else attack_img[data_split_num:]
        self.attack_optim = optim.Adam(self.attacker_model.parameters(), lr = 0.001)
        self.attack_scheduler = lr_scheduler.StepLR(self.attack_optim, step_size = 10, gamma = 0.8)
        
        np.random.seed(1115)
        torch.manual_seed(1115)
        torch.cuda.manual_seed(1115)
        torch.cuda.manual_seed_all(1115)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benckmark = False

        if self.opt.attack_model == 'basicattacker':
            self.train_basicattacker()
        
    def train_basicattacker(self):
        self.splitnn.eval()
        ssim = util.SSIM()
        fig = plt.figure()
        
        best_loss = 100000000
        best_model_wts = None

        total_time = 0.0
        total_flop = 0.0
        total_leng = self.attack_train_img.shape[0]
        for epoch in range(self.opt.attack_epoch):
            train_epoch_loss = 0
            train_epoch_len = 0

            print(('-' * 25) + ('Epoch {0:0>3}'.format(epoch + 1)) + ('-' * 25))
            
            for i in range(0, self.attack_train_img.shape[0], self.opt.attack_batch_size):
                self.splitnn.zero_grads()
                self.attack_optim.zero_grad()
                torch.cuda.empty_cache()
                input_b = self.attack_train_img[i : min(i + self.opt.attack_batch_size, self.attack_train_img.shape[0]), :]
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                modified_b = input_b
                start = time.time()
                with torch.no_grad():
                    if self.opt.attack_before_AG:
                        modified_b = self.AG(modified_b)
                    t = self.splitnn.print_intermediate_features(modified_b)
                end = time.time()
                flops = profile_macs(self.splitnn.client, modified_b)

                pred = self.attacker_model(t)
                loss = nn.MSELoss(reduction = 'mean')(input_b, pred)
                loss.backward()
                self.attack_optim.step()

                train_epoch_loss += loss.item()
                train_epoch_len += 1

                total_time = total_time + (end - start)
                total_flop = total_flop + flops

            print('Train Loss : %0.4f' % (train_epoch_loss / train_epoch_len))
            print('Avg Time : %0.5f' % (total_time / total_leng))
            print('Avg Flop : %0.5f' % (total_flop / total_leng))
            
            test_epoch_loss = 0
            test_epoch_len = 0
            
            for i in range(0, self.attack_test_img.shape[0], self.opt.attack_batch_size):
                self.splitnn.zero_grads()
                self.attack_optim.zero_grad()
                torch.cuda.empty_cache()
                input_b = self.attack_test_img[i : min(i + self.opt.attack_batch_size, self.attack_test_img.shape[0]), :]
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                modified_b = input_b

                with torch.no_grad():
                    if self.opt.attack_before_AG:
                        modified_b = self.AG(modified_b)
                    t = self.splitnn.print_intermediate_features(modified_b)
                    pred = self.attacker_model(t)
                    loss = nn.MSELoss(reduction = 'mean')(input_b, pred)
                    test_epoch_loss += loss.item()
                    test_epoch_len += 1

            print('Test Loss : %0.4f' % (test_epoch_loss / test_epoch_len))
            if (test_epoch_loss / test_epoch_len) <= best_loss:
                print('After Best Loss : {%0.4f}' % (test_epoch_loss / test_epoch_len))
                best_loss = test_epoch_loss / test_epoch_len
                best_model_wts = copy.deepcopy(self.attacker_model.state_dict())
                self.visualize_attack(self.opt.now, epoch, input_b.clone(), pred.clone())

        self.attacker_model.load_state_dict(best_model_wts)
        self.save_attacker_model(self.attacker_model, best_loss)
        print('Best Loss : {%0.4f}' % best_loss)
        return self.attacker_model
   
    def one_image_reconstruction(self, t):
        org = t[0, :].unsqueeze(0)
        fig = plt.figure()
        for i in range(16):
            pred = self.attacker_model(org)
            img = np.transpose(pred.detach().cpu().numpy(), (0,2,3,1))[0]
            plt.subplot(4, 4, i+1)
            plt.imshow(img)
            plt.axis('off')

        plt.tight_layout()
        plt.show()
    
    def test(self, AG, train_img, train_lbl, test_img, test_lbl, target_img):
        L2_loss = 0.0
        SSIM_loss = 0.0
        FID_loss = 0.0
        LPIPS_loss = 0.0
        ACC_loss = 0.0

        #ssim = StructuralSimilarityIndexMeasure(data_range = 1.0)
        fid = FrechetInceptionDistance(feature = 64).to(self.device)
        lpips = LearnedPerceptualImagePatchSimilarity(net_type = 'vgg').to(self.device)
        crossentropy = nn.CrossEntropyLoss()

        data_split_num = 1000 if self.opt.dataset is 'mnist' else 582
        train_img = train_img[:data_split_num]
        train_lbl = train_lbl[:data_split_num]
        if self.opt.defense_name == None or 'Noise' or 'DP' or 'NoPeekNN':
            for i in tqdm(range(0, train_img.shape[0])):
                torch.cuda.empty_cache()
                input_b = np.expand_dims(train_img[i, :], axis = 0)
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = torch.tensor(train_lbl[i], dtype = torch.long).to(self.device)
                t_b = self.splitnn.print_intermediate_features(input_b, noise = True)
                #self.one_image_reconstruction(t_b)
                pred_b = self.attacker_model(t_b)

                L2_b = nn.MSELoss(reduction = 'mean')(input_b, pred_b)
                L2_loss += L2_b.item()

                SSIM_b = ssim(input_b, pred_b)
                SSIM_loss += SSIM_b.item()

                i_b = torch.tensor(input_b.detach().clone() * 255, dtype = torch.uint8)
                i_b = fn.resize(i_b, size = [299, 299])
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = torch.tensor(pred_b.detach().clone() * 255, dtype = torch.uint8)
                p_b = fn.resize(p_b, size = [299, 299])
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)

                fid.update(i_b, real = True)
                fid.update(p_b, real = False)
                FID_b = fid.compute()
                FID_loss += FID_b.item()

                i_b = input_b - 0.1
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = pred_b - 0.1
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)
                LPIPS_b = lpips(i_b, p_b)
                LPIPS_loss += LPIPS_b.item()

                output_b = self.splitnn(pred_b)
                ACC_b = crossentropy(output_b, y_b.view(1))
                ACC_loss += ACC_b.item()

                if i < 50:
                    self.visualize_train(self.opt.now, i, input_b.clone(), None, pred_b.clone(), mode = 'original')

        elif self.opt.defense_name == 'TrapMI':
            for i in tqdm(range(0, train_img.shape[0])):
                torch.cuda.empty_cache()
                input_b = np.expand_dims(train_img[i, :], axis = 0)
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = torch.tensor(train_lbl[i], dtype = torch.long).to(self.device)
                modified_b = AG(input_b)
                t_b = self.splitnn.print_intermediate_features(modified_b)
                pred_b = self.attacker_model(t_b)

                L2_b = nn.MSELoss(reduction = 'mean')(input_b, pred_b)
                L2_loss += L2_b.item()

                SSIM_b = ssim(input_b, pred_b)
                SSIM_loss += SSIM_b.item()

                i_b = torch.tensor(input_b * 255, dtype = torch.uint8)
                i_b = fn.resize(i_b, size = [299, 299])
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = torch.tensor(pred_b * 255, dtype = torch.uint8)
                p_b = fn.resize(p_b, size = [299, 299])
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)

                fid.update(i_b, real = True)
                fid.update(p_b, real = False)
                FID_b = fid.compute()
                FID_loss += FID_b.item()

                i_b = input_b - 0.1
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = pred_b - 0.1
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)
                LPIPS_b = lpips(i_b, p_b)
                LPIPS_loss += LPIPS_b.item()

                output_b = self.splitnn(pred_b)
                ACC_b = crossentropy(output_b, y_b.view(1))
                ACC_loss += ACC_b.item()

                if i < 50:
                    self.visualize_train(self.opt.now, i, input_b.clone(), modified_b.clone(), pred_b.clone(), mode = 'trapmi')

        L2_loss = L2_loss / len(train_lbl)
        SSIM_loss = SSIM_loss / len(train_lbl)
        FID_loss = FID_loss / len(train_lbl)
        LPIPS_loss = LPIPS_loss / len(train_lbl)
        ACC_loss = ACC_loss / len(train_lbl)
        print(('-' * 25) + 'Train Dataset' + ('-' * 25))
        print('L2    Loss : {%0.4f}' % (L2_loss))
        print('SSIM  Loss : {%0.4f}' % (SSIM_loss))
        print('FID   Loss : {%0.4f}' % (FID_loss))
        print('LPIPS Loss : {%0.4f}' % (LPIPS_loss))
        print('ACC   Loss : {%0.4f}' % (ACC_loss))
        
        L2_loss = 0.0
        SSIM_loss = 0.0
        FID_loss = 0.0
        LPIPS_loss = 0.0
        ACC_loss = 0.0

        L2_values = []
        SSIM_values = []
        FID_values = []

        if self.opt.defense_name == None or 'Noise' or 'DP' or 'NoPeekNN':
            for i in tqdm(range(0, test_img.shape[0])):
                torch.cuda.empty_cache()
                input_b = np.expand_dims(test_img[i, :], axis = 0)
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = torch.tensor(test_lbl[i], dtype = torch.long).to(self.device)
                t_b = self.splitnn.print_intermediate_features(input_b)
                pred_b = self.attacker_model(t_b)

                L2_b = nn.MSELoss(reduction = 'mean')(input_b, pred_b)
                L2_loss += L2_b.item()

                SSIM_b = ssim(input_b, pred_b)
                SSIM_loss += SSIM_b.item()

                i_b = torch.tensor(input_b.detach().clone() * 255, dtype = torch.uint8)
                i_b = fn.resize(i_b, size = [299, 299])
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = torch.tensor(pred_b.detach().clone() * 255, dtype = torch.uint8)
                p_b = fn.resize(p_b, size = [299, 299])
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)

                fid.update(i_b, real = True)
                fid.update(p_b, real = False)
                FID_b = fid.compute()
                FID_loss += FID_b.item()

                i_b = input_b - 0.1
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = pred_b - 0.1
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)
                LPIPS_b = lpips(i_b, p_b)
                LPIPS_loss += LPIPS_b.item()

                output_b = self.splitnn(pred_b)
                ACC_b = crossentropy(output_b, y_b.view(1))
                ACC_loss += ACC_b.item()

                if i < 50:
                    self.visualize_test(self.opt.now, i, input_b.clone(), None, pred_b.clone(), mode = 'original')

                L2_values.append(L2_b.item())
                SSIM_values.append(SSIM_b.item())
                FID_values.append(FID_b.item())

        elif self.opt.defense_name == 'TrapMI':
            for i in tqdm(range(0, test_img.shape[0])):
                torch.cuda.empty_cache()
                input_b = np.expand_dims(test_img[i, :], axis = 0)
                input_b = torch.tensor(input_b, dtype = torch.float32).to(self.device)
                y_b = torch.tensor(test_lbl[i], dtype = torch.long).to(self.device)
                modified_b = AG(input_b)
                t_b = self.splitnn.print_intermediate_features(modified_b)
                pred_b = self.attacker_model(t_b)

                L2_b = nn.MSELoss(reduction = 'mean')(input_b, pred_b)
                L2_loss += L2_b.item()

                SSIM_b = ssim(input_b, pred_b)
                SSIM_loss += SSIM_b.item()
                
                i_b = torch.tensor(input_b * 255, dtype = torch.uint8)
                i_b = fn.resize(i_b, size = [299, 299])
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = torch.tensor(pred_b * 255, dtype = torch.uint8)
                p_b = fn.resize(p_b, size = [299, 299])
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)

                fid.update(i_b, real = True)
                fid.update(p_b, real = False)
                FID_b = fid.compute()
                FID_loss += FID_b.item()

                i_b = input_b - 0.1
                i_b = torch.cat([i_b, i_b, i_b], dim = 1)
                p_b = pred_b - 0.1
                p_b = torch.cat([p_b, p_b, p_b], dim = 1)
                LPIPS_b = lpips(i_b, p_b)
                LPIPS_loss += LPIPS_b.item()

                output_b = self.splitnn(pred_b)
                ACC_b = crossentropy(output_b, y_b.view(1))
                ACC_loss += ACC_b.item()

                if i < 50:
                    self.visualize_test(self.opt.now, i, input_b.clone(), modified_b.clone(), pred_b.clone(), mode = 'trapmi')
                L2_values.append(L2_b.item())
                SSIM_values.append(SSIM_b.item())
                FID_values.append(FID_b.item())


        L2_loss = L2_loss / len(test_lbl)
        SSIM_loss = SSIM_loss / len(test_lbl)
        FID_loss = FID_loss / len(test_lbl)
        LPIPS_loss = LPIPS_loss / len(test_lbl)
        ACC_loss = ACC_loss / len(test_lbl)
        print(('-' * 25) + 'Test Dataset' + ('-' * 25))
        print('L2    Loss : {%0.4f}' % (L2_loss))
        print('SSIM  Loss : {%0.4f}' % (SSIM_loss))
        print('FID   Loss : {%0.4f}' % (FID_loss))
        print('LPIPS Loss : {%0.4f}' % (LPIPS_loss))
        print('ACC   Loss : {%0.4f}' % (ACC_loss))

        L2_mean, L2_ci = self.calculate_ci(L2_values)
        print(f'L2    Loss : {L2_mean:.4f} (95% CI: {L2_ci[0]:.4f} - {L2_ci[1]:.4f})')

        SSIM_mean, SSIM_ci = self.calculate_ci(SSIM_values)
        print(f'SSIM  Loss : {SSIM_mean:.4f} (95% CI: {SSIM_ci[0]:.4f} - {SSIM_ci[1]:.4f})')

        FID_mean, FID_ci = self.calculate_ci(FID_values)
        print(f'FID   Loss : {FID_mean:.4f} (95% CI: {FID_ci[0]:.4f} - {FID_ci[1]:.4f})')

        L2_std = np.std(L2_values)
        SSIM_std = np.std(SSIM_values)
        FID_std = np.std(FID_values)

        print(f'L2    Loss : {L2_mean:.4f} ± {L2_std:.4f}')
        print(f'SSIM  Loss : {SSIM_mean:.4f} ± {SSIM_std:.4f}')
        print(f'FID   Loss : {FID_mean:.4f} ± {FID_std:.4f}')

    def visualize_attack(self, now, epoch, image_org, image_pred):
        image_org = np.transpose(image_org.detach().cpu().numpy(), (0,2,3,1))
        image_pred = np.transpose(image_pred.detach().cpu().numpy(), (0,2,3,1))

        for i in range(len(image_org)):
            fig = plt.figure()
            plt.subplot(1, 2, 1)
            plt.imshow(image_org[i])
            plt.axis('off')
            plt.title('org')

            plt.subplot(1, 2, 2)
            plt.imshow(image_pred[i])
            plt.axis('off')
            plt.title('pred')

            save_path = './saved_model/{}/visualization/attack/{}'.format(now, epoch)
            util.check_dir(save_path)
            plt.savefig(os.path.join(save_path, '{0:0>2}.png'.format(i)))
            plt.close()
            plt.clf()

    def visualize_train(self, now, cnt, image_org, image_mod, image_pred, mode):
        fig = plt.figure()
        if mode in ['trapmi']:
            image_org = np.transpose(image_org.detach().cpu().numpy(), (0,2,3,1))
            image_mod = np.transpose(image_mod.detach().cpu().numpy(), (0,2,3,1))
            image_pred = np.transpose(image_pred.detach().cpu().numpy(), (0,2,3,1))

            plt.subplot(1, 3, 1)
            plt.imshow(image_org[0])
            plt.axis('off')
            plt.title('org')

            plt.subplot(1, 3, 2)
            plt.imshow(image_mod[0])
            plt.axis('off')
            plt.title('mod')

            plt.subplot(1, 3, 3)
            plt.imshow(image_pred[0])
            plt.axis('off')
            plt.title('pred')

        elif mode in ['original']:
            image_org = np.transpose(image_org.detach().cpu().numpy(), (0,2,3,1))
            image_pred = np.transpose(image_pred.detach().cpu().numpy(), (0,2,3,1))

            plt.subplot(1, 2, 1)
            plt.imshow(image_org[0])
            plt.axis('off')
            plt.title('org')

            plt.subplot(1, 2, 2)
            plt.imshow(image_pred[0])
            plt.axis('off')
            plt.title('pred')

        save_path = './saved_model/{}/visualization/train/'.format(now)
        util.check_dir(save_path)
        plt.savefig(os.path.join(save_path, '{:0>2}.png'.format(cnt)))
        plt.close()
        plt.clf()


    def visualize_test(self, now, cnt, image_org, image_mod, image_pred, mode):
        fig = plt.figure()
        if mode in ['trapmi']:
            image_org = np.transpose(image_org.detach().cpu().numpy(), (0,2,3,1))
            image_mod = np.transpose(image_mod.detach().cpu().numpy(), (0,2,3,1))
            image_pred = np.transpose(image_pred.detach().cpu().numpy(), (0,2,3,1))

            plt.subplot(1, 3, 1)
            plt.imshow(image_org[0])
            plt.axis('off')
            plt.title('org')

            plt.subplot(1, 3, 2)
            plt.imshow(image_mod[0])
            plt.axis('off')
            plt.title('mod')

            plt.subplot(1, 3, 3)
            plt.imshow(image_pred[0])
            plt.axis('off')
            plt.title('pred')

        elif mode in ['original']:
            image_org = np.transpose(image_org.detach().cpu().numpy(), (0,2,3,1))
            image_pred = np.transpose(image_pred.detach().cpu().numpy(), (0,2,3,1))

            plt.subplot(1, 2, 1)
            plt.imshow(image_org[0])
            plt.axis('off')
            plt.title('org')

            plt.subplot(1, 2, 2)
            plt.imshow(image_pred[0])
            plt.axis('off')
            plt.title('pred')

        save_path = './saved_model/{}/visualization/test/'.format(now)
        util.check_dir(save_path)
        plt.savefig(os.path.join(save_path, '{:0>2}.png'.format(cnt)))
        plt.close()
        plt.clf()

    def calculate_ci(self, data, confidence=0.95):
        mean = np.mean(data)
        sem = stats.sem(data)
        ci = stats.t.interval(confidence, len(data)-1, loc=mean, scale=sem)
        return mean, ci

    def save_attacker_model(self, model, loss):
        save_path = './saved_model/{}/'.format(self.opt.now)
        model_weights = copy.deepcopy(model.state_dict())
        torch.save(model_weights, os.path.join(save_path, 'Attack_{:0.4f}.pt'.format(loss)))
