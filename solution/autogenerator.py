from torch.optim import lr_scheduler
from torchvision import models

import os
import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import loss
import copy
import random
import functools
import itertools
import torchsummary
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class AutoGenerator(nn.Module):
    def __init__(self, opt, splitnn, device):
        super(AutoGenerator, self).__init__()
        self.opt = opt
        self.splitnn = splitnn
        self.device = device

        self.G = self.define_generator(input_nc = self.opt.input_nc, output_nc = self.opt.output_nc, dataset = self.opt.dataset, ngf = self.opt.ngf, norm = 'batch', use_dropout = False, init_type = 'normal').to(self.device)
        self.D = self.define_discriminator(input_nc = self.opt.input_nc, ndf = self.opt.ndf, n_layers_D = self.opt.n_layers_D, norm = 'batch', init_type = 'normal').to(self.device)
        self.V = self.define_ftm(input_nc = self.opt.input_nc, dataset = self.opt.dataset)

        self.fake_pool = ImagePool(self.opt.pool_size)

        self.criterionGAN = loss.GANLoss('lsgan').to(self.device)
        self.criterionAUX = loss.AuxLoss(self.opt.num_class).to(self.device)
        self.criterionSIM = loss.SIMLoss(self.opt).to(self.device)
        self.criterionIdt = torch.nn.L1Loss().to(self.device)
        self.criterionFTM = torch.nn.MSELoss(reduction = 'mean').to(self.device)

        self.optimizer_G = torch.optim.Adam(itertools.chain(self.G.parameters()), lr = self.opt.gan_lr, betas = (0.5, 0.999))
        self.optimizer_D = torch.optim.Adam(itertools.chain(self.D.parameters()), lr = self.opt.dis_lr, betas = (0.5, 0.999))

        self.scheduler_G = lr_scheduler.StepLR(self.optimizer_G, step_size = 10, gamma = 0.8)
        self.scheduler_D = lr_scheduler.StepLR(self.optimizer_D, step_size = 10, gamma = 0.8)

    def define_generator(self, input_nc, output_nc, dataset, ngf, norm, use_dropout, init_type, init_gain = 0.02):
        net = None
        norm_layer = self.get_norm_layer(norm_type = norm)
        if self.opt.gan_mode == 'resnet':
            net = ResNetGenerator(input_nc, output_nc, dataset, ngf, norm_layer, use_dropout)
        elif self.opt.gan_mode == 'unet_128':
            net = UnetGenerator(input_nc, output_nc, dataset, 7, ngf, norm_layer, use_dropout)
        elif self.opt.gan_mode == 'unet_256':
            net = UnetGenerator(input_nc, output_nc, dataset, 8, ngf, norm_layer, use_dropout)
        else:
            raise NotImplementedError('Generator model name [%s] is not recognized' % self.opt.gan_mode)
        print(('-' * 25) + ('Generator Architecture') + ('-' * 25))
        torchsummary.summary(net, (self.opt.input_nc, self.opt.img_size, self.opt.img_size), device = 'cpu')
        return init_net(net, init_type, init_gain)

    def define_discriminator(self, input_nc, ndf, n_layers_D = 3, norm = 'batch', init_type = 'normal', init_gain = 0.02):
        net = None
        norm_layer = self.get_norm_layer(norm_type = norm)
        if self.opt.dis_mode == 'basic':
            net = NLayerDiscriminator(input_nc, ndf, n_layers = 3, norm_layer = norm_layer, num_class = self.opt.num_class)

        elif self.opt.dis_mode == 'n_layers':
            net = NLayerDiscriminator(input_nc, ndf, n_layers_D, norm_layer = norm_layer, num_class = self.opt.num_class)

        else:
            raise NotImplementedError('Discriminator model name [%s] is not recognized' % self.opt.dis_mode)
        print(('-' * 25) + ('Discriminator Architecture') + ('-' * 25))
        torchsummary.summary(net, (self.opt.input_nc, self.opt.img_size, self.opt.img_size), device = 'cpu')
        return init_net(net, init_type, init_gain)

    def define_ftm(self, input_nc, dataset):
        net = None
        if self.opt.ftm_mode == 'vgg16':
            net = VGG16(input_nc, dataset, pretrained = True).to(self.device)
        else:
            raise NotImplementedError('VGG model name [%s] is not recognized' % self.opt.vgg_mode)
        print(('-' * 25) + ('VGG Architecture') + ('-' * 25))
        #torchsummary.summary(net, (self.opt.input_nc, self.opt.img_size, self.opt.img_size), device = 'cpu')
        return net

    def set_input(self, input_b, trapmi_b, y_b):
        self.real_A = input_b
        self.real_B = trapmi_b
        self.real_y = y_b

    def set_loss_calculation(self, epoch):
        self.stack_loss_Adv = 0.0
        self.stack_loss_AUX = 0.0
        self.stack_loss_DIS = 0.0
        self.stack_loss_SIM = 0.0
        self.stack_loss_idt = 0.0
        self.stack_loss_FTM = 0.0
        self.stack_batch = 1
        self.epoch = epoch

        if epoch == 0:
            txt_mode = 'w'
        else:
            txt_mode = 'a'

        txt_path = './saved_model/{}/'.format(self.opt.now)
        self.txt = open(os.path.join(txt_path, 'loss.txt'), txt_mode)

    def print_loss_calculation(self):
        loss_Adv = self.stack_loss_Adv / self.stack_batch
        loss_SIM = self.stack_loss_SIM / self.stack_batch
        loss_idt = self.stack_loss_idt / self.stack_batch
        loss_FTM = self.stack_loss_FTM / self.stack_batch

        loss_AUX = self.stack_loss_AUX / self.stack_batch
        loss_DIS = self.stack_loss_DIS / self.stack_batch
        ment = 'Adv: {%0.4f} SIM: {%0.4f} idt: {%0.4f} FTM: {%0.4f} | AUX: {%0.4f} DIS: {%0.4f}' % (loss_Adv, loss_SIM, loss_idt, loss_FTM, loss_AUX, loss_DIS)
        self.txt.write('Epoch {} '.format(self.epoch) + ment + '\n')
        del self.stack_loss_Adv, self.stack_loss_AUX, self.stack_loss_DIS, self.stack_loss_SIM, self.stack_loss_idt,  self.stack_loss_FTM, self.stack_batch

    def save_weights(self, opt, acc):
        self.txt.close()
        save_path = './saved_model/{}/'.format(opt.now)
        G_weights = copy.deepcopy(self.G.state_dict())
        D_weights = copy.deepcopy(self.D.state_dict())
        torch.save(G_weights, os.path.join(save_path, 'G_{:0.4f}.pt'.format(acc)))
        torch.save(D_weights, os.path.join(save_path, 'D_{:0.4f}.pt'.format(acc)))

    def forward(self):
        self.fake_B = self.G(self.real_A.to(self.device))

        if self.opt.lambda_IDT > 0.0:
            self.idt_A = self.G(self.real_B.to(self.device))

        if self.opt.lambda_FTM > 0.0:
            self.ftm_real_B = self.V(self.real_B.to(self.device))
            self.ftm_fake_B = self.V(self.fake_B.to(self.device))

    def backward_D(self):
        fake_B = self.fake_pool.query(self.fake_B)
        self.loss_DIS, self.loss_AUX = self.backward_D_basic(self.D, self.real_B, fake_B)
    
    def backward_D_basic(self, netD, real, fake):
        pred_real_g, pred_real_y = netD(real)
        pred_fake_g, pred_fake_y = netD(fake)
        
        loss_AUX_real = self.criterionAUX(pred_real_y.log(), self.real_y)
        loss_AUX_fake = self.criterionAUX(pred_fake_y.log(), self.real_y)
        loss_AUX = (loss_AUX_real + loss_AUX_fake) * 0.5 * self.opt.lambda_AUX

        loss_D_real = self.criterionGAN(pred_real_g, True)
        loss_D_fake = self.criterionGAN(pred_fake_g, False)
        loss_DIS = (loss_D_real + loss_D_fake) * 0.5 * self.opt.lambda_DIS

        loss_D = (loss_AUX + loss_DIS) * 0.5
        loss_D.backward(retain_graph = True)
        return loss_DIS, loss_AUX

    def compute_G_loss(self):
        fakeB = self.fake_B
        self.batch_count = fakeB.shape[0]
        if self.opt.lambda_ADV > 0.0:
            pred_fakeB = self.D(fakeB)[0]
            self.loss_Adv = self.criterionGAN(pred_fakeB, True).mean() * self.opt.lambda_ADV
        else:
            self.loss_Adv = 0.0
        
        if self.opt.lambda_SIM > 0.0:
            self.loss_SIM = self.criterionSIM(self.real_B, self.fake_B) * self.opt.lambda_SIM
        else:
            self.loss_SIM = 0.0

        if self.opt.lambda_IDT > 0.0:
            self.loss_idt = self.criterionIdt(self.idt_A, self.real_B) * self.opt.lambda_IDT
        else:
            self.loss_idt = torch.tensor(0)

        if self.opt.lambda_FTM > 0.0:
            self.loss_FTM = self.criterionFTM(self.ftm_real_B, self.ftm_fake_B) * self.opt.lambda_FTM
        else:
            self.loss_FTM = torch.tensor(0)

        self.loss_G = self.loss_Adv + self.loss_SIM + self.loss_idt + self.loss_FTM
        return self.loss_G

    def set_requires_grad(self, nets, requires_grad = False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def get_norm_layer(self, norm_type = 'instance'):
        if norm_type == 'batch':
            norm_layer = functools.partial(nn.BatchNorm2d, affine = True, track_running_stats = True)
        elif norm_type == 'instance':
            norm_layer = functools.partial(nn.InstanceNorm2d, affine = False, track_running_stats = False)
        elif norm_type == 'none':
            def norm_layer(x):
                return Identity()
        else:
            raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
        return norm_layer

    def optimize_parameters(self):
        self.forward()

        # Update Discriminator
        self.set_requires_grad([self.D], True)
        self.optimizer_D.zero_grad()
        self.backward_D()
        self.optimizer_D.step()

        # Update Generator
        self.set_requires_grad([self.D], False)
        self.set_requires_grad([self.G], True)
        self.optimizer_G.zero_grad()
        self.loss_G = self.compute_G_loss()
        self.loss_G.backward(retain_graph = True)
        self.optimizer_G.step()
    
        self.stack_loss_Adv += self.loss_Adv.detach()
        self.stack_loss_AUX += self.loss_AUX.detach()
        self.stack_loss_DIS += self.loss_DIS.detach()
        self.stack_loss_SIM += self.loss_SIM.detach()
        self.stack_loss_idt += self.loss_idt.detach()
        self.stack_loss_FTM += self.loss_FTM.detach()
        self.stack_batch += self.batch_count

class ResNetGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, dataset, ngf = 64, norm_layer = nn.BatchNorm2d, use_dropout = False, n_blocks = 6, padding_type = 'reflect', no_antialias = True):
        assert(n_blocks >= 0)
        super(ResNetGenerator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer = nn.InstanceNorm2d

        model = [nn.ReflectionPad2d(3),
                nn.Conv2d(input_nc, ngf, kernel_size = 7, padding = 0, bias = use_bias),
                norm_layer(ngf),
                nn.LeakyReLU(0.2, True)]

        n_downsampling = 3
        for i in range(n_downsampling):
            mult = 2 ** i
            if(no_antialias):
                model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size = 3, stride = 2, padding = 1, bias = use_bias), norm_layer(ngf * mult * 2)]#, nn.LeakyReLU(0.2, True)]

            else:
                model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size = 3, stride = 1, padding = 1, bias = use_bias), norm_layer(ngf * mult * 2), nn.LeakyReLU(0.2, True), Downsample(ngf * mult * 2)]

        mult = 2 ** n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult, padding_type = padding_type, norm_layer = norm_layer, use_dropout = use_dropout, use_bias = use_bias)]

        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size = 3, stride = 2, padding = 1, output_padding = 1, bias = use_bias), norm_layer(int(ngf * mult / 2)), nn.LeakyReLU(0.2, True)]

        if dataset == 'yale':
            model += [nn.ReflectionPad2d(2)]

        model += [nn.Conv2d(ngf, output_nc, kernel_size=5, padding=0)]
        model += [nn.Sigmoid()]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        output = self.model(input)
        clamp = Clamp().apply
        output = clamp(output, 0.0, 1.0)
        return output

class UnetGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, dataset, num_downs, ngf = 64, norm_layer = nn.BatchNorm2d, use_dropout = False):
        super(UnetGenerator, self).__init__()
        unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc = None, submodule = None, norm_layer = norm_layer, innermost = True)
        for i in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc = None, submodule = unet_block, norm_layer = norm_layer, use_dropout = use_dropout)
        unet_block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, input_nc = None, submodule = unet_block, norm_layer = norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, input_nc = None, submodule = unet_block, norm_layer = norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf * 1, ngf * 2, input_nc = None, submodule = unet_block, norm_layer = norm_layer)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc = input_nc, submodule = unet_block, outermost = True, norm_layer = norm_layer)

    def forward(self, input):
        output = self.model(input)
        clamp = Clamp().apply
        output = clamp(output, 0.0, 1.0)
        return output

class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf = 64, n_layers = 3, norm_layer = nn.BatchNorm2d, num_class = 10):
        self.num_class = num_class
        super(NLayerDiscriminator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size = kw, stride = 2, padding = padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            if n >= 4: kw = 3
            sequence += [nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size = kw, stride = 2, padding = padw, bias = use_bias), norm_layer(ndf * nf_mult), nn.LeakyReLU(0.2, True)]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)

        kw = 3
        sequence += [nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size = kw, stride = 1, padding = padw, bias = use_bias), norm_layer(ndf * nf_mult), nn.LeakyReLU(0.2, True)]

        self.model = nn.Sequential(*sequence)

        self.fc_dis = nn.Conv2d(ndf * nf_mult, 1, kernel_size = kw, stride = 1, padding = padw)
        self.fc_aux = nn.Conv2d(ndf * nf_mult, num_class, kernel_size = kw, stride = 1, padding = padw)
        self.softmax = nn.Softmax(dim = 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        output_feature = self.model(input)
        fc_dis = self.fc_dis(output_feature)
        fc_aux = self.fc_aux(output_feature)
        
        classes = self.softmax(fc_aux).view(-1, self.num_class).squeeze(1)
        realfake = self.sigmoid(fc_dis).view(-1, 1).squeeze(1)
        return realfake, classes

class ResnetBlock(nn.Module):
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size = 3, padding = p, bias = use_bias), norm_layer(dim)]
        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out

class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc = None, submodule = None, outermost = False, innermost = False, norm_layer = nn.BatchNorm2d, use_dropout = False):
        super(UnetSkipConnectionBlock, self).__init__()
        self.outermost = outermost
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size = 4, stride = 2, padding = 1, bias = use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.LeakyReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size = 4, stride = 2, padding = 1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size = 4, stride = 2, padding = 1, bias = use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size = 4, stride = 2, padding = 1, bias = use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]

            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            output = self.model(x)
            return output
        else:
            output = self.model(x)
            return torch.cat([x, output], 1)

class Normalize(nn.Module):
    def __init__(self, power = 2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim = True).pow(1. / self.power)
        out = x.div(norm + 1e-7)
        return out

class ImagePool():
    def __init__(self, pool_size):
        self.pool_size = pool_size
        if self.pool_size > 0:
            self.num_imgs = 0
            self.images = []

    def query(self, images):
        if self.pool_size == 0:
            return images
        return_images = []
        for image in images:
            image = torch.unsqueeze(image.data, 0)
            if self.num_imgs < self.pool_size:
                self.num_imgs += 1
                self.images.append(image)
                return_images.append(image)
            else:
                p = random.uniform(0, 1)
                if p > 0.5:
                    random_id = random.randint(0, self.pool_size - 1)
                    tmp = self.images[random_id].clone()
                    self.images[random_id] = image
                    return_images.append(tmp)
                else:
                    return_images.append(image)
        return_images = torch.cat(return_images, 0)
        return return_images

def VGG16(input_nc, dataset, pretrained = True):
    nvf = 64
    vgg = models.vgg16(pretrained = pretrained)
    net = [nn.Conv2d(input_nc, 3, kernel_size = 3, stride = 1, padding = 1, dilation = 1, groups = 1)]
    if dataset == 'mnist':
        net.extend(list(vgg.features[:-2]))
    elif dataset == 'yale':
        net.extend(list(vgg.features))
    net += [nn.Flatten()]
    model = nn.Sequential(*net)
    
    for param in model.parameters():
        param.requires_grad_(False)

    return model

def init_net(net, init_type = 'normal', init_gain = 0.02, initialize_weights = True):
    if initialize_weights:
        init_weights(net, init_type, init_gain)
    return net

def init_weights(net, init_type = 'normal', init_gain = 0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, a = 0, mode = 'fan_in')
            elif init_type == 'orthogonal':
                nn.init.orthogonal_(m.weight.data, gain = init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)
    net.apply(init_func)


class Identity(nn.Module):
    def forward(self, x):
        return x

class Clamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, min, max):
        return input.clamp(min = min, max = max)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone(), None, None
