import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicNet(nn.Module):
    def __init__(self, opt):
        super(BasicNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels = opt.num_channel, out_channels = opt.ncf, kernel_size = opt.ks, padding = 1, stride = opt.ss)
        self.bn1 = nn.BatchNorm2d(opt.ncf)
        self.pool1 = nn.MaxPool2d(kernel_size = opt.ks - 1)
        self.relu1 = nn.LeakyReLU(0.2, True)
        self.conv2 = nn.Conv2d(opt.ncf, opt.ncf * 2, kernel_size = opt.ks, padding = 1, stride = opt.ss)
        self.bn2 = nn.BatchNorm2d(opt.ncf * 2)
        self.pool2 = nn.MaxPool2d(kernel_size = opt.ks - 1)
        self.relu2 = nn.LeakyReLU(0.2, True)
        self.conv3 = nn.Conv2d(opt.ncf * 2, opt.ncf * 4, kernel_size = opt.ks, padding = 1, stride = opt.ss)
        self.bn3 = nn.BatchNorm2d(opt.ncf * 4)
        self.pool3 = nn.MaxPool2d(kernel_size = opt.ks - 1)
        self.relu3 = nn.LeakyReLU(0.2, True)
        self.conv4 = nn.Conv2d(opt.ncf * 4, opt.ncf * 8, kernel_size = opt.ks, padding = 1, stride = opt.ss)
        self.bn4 = nn.BatchNorm2d(opt.ncf * 8)
        self.pool4 = nn.MaxPool2d(kernel_size = opt.ks - 1)
        self.relu4 = nn.LeakyReLU(0.2, True)
        self.flat = nn.Flatten()
        self.L1 = nn.Linear(opt.ncf * 8, opt.num_class)

        self.sequence1 = [self.conv1, self.bn1, self.pool1, self.relu1]
        self.sequence2 = [self.conv2, self.bn2, self.pool2, self.relu2]
        self.sequence3 = [self.conv3, self.bn3, self.pool3, self.relu3]
        self.sequence4 = [self.conv4, self.bn4, self.pool4, self.relu4]
        self.final = [self.flat, self.L1]

class BasicFirstNet(BasicNet):
    def __init__(self, opt):
        super().__init__(opt)
        if opt.split_point == 1:
            sequence = self.sequence1
        elif opt.split_point == 2:
            sequence = self.sequence1 + self.sequence2
        elif opt.split_point == 3:
            sequence = self.sequence1 + self.sequence2 + self.sequence3
        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)

class BasicSecondNet(BasicNet):
    def __init__(self, opt):
        super().__init__(opt)
        
        if opt.dataset == 'yale':
            self.sequence5 = [nn.Conv2d(opt.ncf * 8, opt.ncf * 8, kernel_size = opt.ks, padding = 1, stride = opt.ss)
                    , nn.BatchNorm2d(opt.ncf * 8)
                    , nn.MaxPool2d(kernel_size = opt.ks)]
                    #, nn.Conv2d(opt.ncf * 8, opt.ncf * 8, kernel_size = 2, padding = 0, stride = 1)]
        else:
            self.sequence5 = [nn.Identity()]

        if opt.split_point == 1:
            sequence = self.sequence2 + self.sequence3 + self.sequence4 + self.sequence5 + self.final
        elif opt.split_point == 2:
            sequence = self.sequence3 + self.sequence4 + self.sequence5 + self.final
        elif opt.split_point == 3:
            sequence = self.sequence4 + self.sequence5 + self.final

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)



