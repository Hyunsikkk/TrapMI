import torch
import torch.nn as nn
from typing import cast


class VGGNet(nn.Module):
    def __init__(self, opt, f, num_classes = 10, init_weights = True):
        super(VGGNet, self).__init__()
        cfgs = {'10': [64, 'M', 128, 'M', 256, 'M', 512, 'M', 512, 'M'],
                '11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512],
                '13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
                '16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']}
        cfgs1 = {'10': [64, 'M'],
                 '11': [64, 'M'],
                 '13': [64, 64, 'M', 128],
                 '16': [64, 64, 'M', 128, 128, 'M']}
        cfgs2 = {'10': [128, 'M', 256, 'M'],
                 '11': [128, 'M', 256, 256, 'M'],
                 '13': [128, 'M', 256, 256, 'M'],
                 '16': [256, 256, 256, 'M']}
        cfgs3 = {'10': [512, 'M'],
                 '11': [512, 512, 'M'],
                 '13': [512, 512, 'M'],
                 '16': [512, 512, 512, 'M']}
        cfgs4 = {'10': [512, 'M'],
                 '11': [512],
                 '13': [512, 512, 'M'],
                 '16': [512, 512, 512, 'M']}

        self.opt = opt
        self.in_channels = self.opt.input_nc
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flat = nn.Flatten()
        self.classifier = nn.Sequential(nn.Linear(512 * 1 * 1, 512), nn.ReLU(True), nn.Dropout(), nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(), nn.Linear(512, num_classes))
        f = str(f)
        self.sequence1 = self.make_layers(cfgs1[f], batch_norm = True)
        self.sequence2 = self.make_layers(cfgs2[f], batch_norm = True)
        self.sequence3 = self.make_layers(cfgs3[f], batch_norm = True)
        self.sequence4 = self.make_layers(cfgs4[f], batch_norm = True)
        self.final = [self.avgpool, self.flat, self.classifier]
        if init_weights:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode = 'fan_out', nonlinearity = 'relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    nn.init.constant_(m.bias, 0)

    def make_layers(self, cfg, batch_norm = False):
        layers = []
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size = 2, stride = 2)]
            else:
                v = cast(int, v)
                conv2d = nn.Conv2d(self.in_channels, v, kernel_size = 3, padding = 1)
                if batch_norm:
                    layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace = True)]
                else:
                    layers += [conv2d, nn.ReLU(inplace = True)]
                self.in_channels = v
        return layers

class VGGFirstNet(VGGNet):
    def __init__(self, opt, f):
        super().__init__(opt, f)
        if opt.split_point == 1:
            sequence = self.sequence1
        elif opt.split_point == 2:
            sequence = self.sequence1 + self.sequence2
        elif opt.split_point == 3:
            sequence = self.sequence1 + self.sequence2 + self.sequence3

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)

class VGGSecondNet(VGGNet):
    def __init__(self, opt, f):
        super().__init__(opt, f)
        if opt.split_point == 1:
            sequence = self.sequence2 + self.sequence3 + self.sequence4 + self.final
        elif opt.split_point == 2:
            sequence = self.sequence3 + self.sequence4 + self.final
        elif opt.split_point == 3:
            sequence = self.sequence4 + self.final

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        output = self.model(x)
        return self.model(x)
