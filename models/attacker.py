import torch
import torch.nn as nn
import torch.nn.functional as F

class shallowattacker(nn.Module):
    def __init(self):
        super().__init()
        self.layers = torch.nn.Sequential(
                torch.nn.Linear(500, 1000),
                torch.nn.ReLU(),
                torch.nn.Linear(1000, 1000),
                torch.nn.ReLU(),
                torch.nn.Linear(1000, 784),
                torch.nn.ReLU())

    def forward(self, x):
        return self.layers(x)

class basicattacker(nn.Module):
    def __init__(self, inter_size, img_size):
        super(basicattacker, self).__init__()
        self.d = inter_size[0]
        self.h = inter_size[1]
        self.img_size = img_size

        model = []
        before = self.d
        after = before

        while after > 1:
            after = int(after / 2)
            model += [nn.Conv2d(before, after, kernel_size = 2, padding = 1),
                    nn.BatchNorm2d(after),
                    nn.ReflectionPad2d(1),
                    nn.Conv2d(after, after, kernel_size = 2, padding = 1),
                    nn.BatchNorm2d(after)]
            before = after

        model += [nn.Flatten(),
                nn.Linear(self.h * self.h, self.img_size * self.img_size),
                nn.ReLU(),
                nn.Dropout(p = 0.2)]

        self.model = nn.Sequential(*model)
        self.clamp = Clamp().apply

    def forward(self, x):
        output = self.model(x)
        output = output.view(-1, 1, self.img_size, self.img_size)
        output = self.clamp(output, 0.0, 1.0)
        return output

class deepattacker(nn.Module):
    def __init__(self, inter_size, img_size):
        super(deepattacker, self).__init__()
        self.d = inter_size[0]
        self.h = inter_size[1]
        self.img_size = img_size

        model = []
        before = self.d
        after = before

        while after > 1:
            after = int(after / 2)
            model += [nn.ReflectionPad2d(2),
                    nn.Conv2d(before, after, kernel_size = 2, stride = 1, padding = 1),
                    nn.BatchNorm2d(after),
                    ResnetBlock(after),
                    ResnetBlock(after),
                    ResnetBlock(after),
                    nn.Conv2d(after, after, kernel_size = 2, stride = 1, padding = 1),
                    nn.BatchNorm2d(after),
                    nn.Conv2d(after, after, kernel_size = 2, stride = 1, padding = 1),
                    nn.BatchNorm2d(after),
                    nn.LeakyReLU(0.2)]

            before = after
        
        model += [nn.Flatten(),
                nn.Linear(self.h * self.h, self.img_size * self.img_size),
                nn.ReLU()]
                
        
        self.model = nn.Sequential(*model)
        self.clamp = Clamp().apply

    def forward(self, x):
        output = self.model(x)
        output = output.view(-1, 1, self.img_size, self.img_size)
        output = self.clamp(output, 0.0, 1.0)
        return output

class Clamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, min, max):
        return input.clamp(min = min, max = max)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone(), None, None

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


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim)

    def build_conv_block(self, dim):
        conv_block = []
        conv_block += [nn.ReflectionPad2d(1)]
        conv_block += [nn.Conv2d(dim, dim, kernel_size = 3, padding = 0, bias = False), nn.BatchNorm2d(dim)]
        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out

