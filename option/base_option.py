import os
import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import argparse
import util

class BaseOption():
    def __init__(self):
        self.initialized_base = False
        self.initialized_attack = False
        self.initialized_defense = False
        self.parser = argparse.ArgumentParser(formatter_class = argparse.ArgumentDefaultsHelpFormatter)

    def initialize_base(self, parser):
        parser.add_argument('--now', type = str, default = 'now')
        parser.add_argument('--pretrained_model', type = bool, default = False)
        parser.add_argument('--model_name', type = str, default = 'basicnet')
        parser.add_argument('--num_epochs', type = int, default = 15)
        parser.add_argument('--batch_size', type = int, default = 64)
        parser.add_argument('--dataset', type = str, default = 'mnist')
        parser.add_argument('--img_size', type = int, default = 28)
        parser.add_argument('--ncf', type = int, default = 64)
        parser.add_argument('--ks', type = int, default = 3)
        parser.add_argument('--ss', type = int, default = 2)
        parser.add_argument('--split_point', type = int, default = 2)
        parser.add_argument('--epoch', type = int or str, default = '-1')
        parser.add_argument('--acc', type = float, default = 0)
        parser.add_argument('--num_class', type = int, default = 10)
        parser.add_argument('--num_channel', type = int, default = 1)
        parser.add_argument('--a', type = int, default = 1)

        self.initialized_base = True
        return parser

    def initialize_attack(self, parser):
        parser.add_argument('--attack_model', type = str, default = 'basicattacker')
        parser.add_argument('--attack_epoch', type = int, default = 15)
        parser.add_argument('--attack_batch_size', type = int, default = 50)
        parser.add_argument('--attack_dataset', type = str, default = 'emnist')
        parser.add_argument('--attack_before_AG', type = bool, default = False)

        self.initialized_attack = True
        self.parser = parser
        return self.parser

    def initialize_defense(self, parser):
        parser.add_argument('--pretrained_defense', type = bool, default = False)
        parser.add_argument('--defense_name', type = str, default = 'None')
        parser.add_argument('--target_dataset', type = str, default = 'emnist')
        parser.add_argument('--trapmi_train', type = bool, default = False)
        parser.add_argument('--trapmi_test', type = bool, default = False)
        parser.add_argument('--ag_epoch', type = int, default = 10)
        parser.add_argument('--input_nc', type = int, default = 1)
        parser.add_argument('--output_nc', type = int, default = 1)
        parser.add_argument('--ngf', type = int, default = 64)
        parser.add_argument('--pool_size', type = int, default = 0)
        parser.add_argument('--ndf', type = int, default = 64)
        parser.add_argument('--n_layers_D', type = int, default = 3)
        parser.add_argument('--gan_lr', type = float, default = 0.005)
        parser.add_argument('--dis_lr', type = float, default = 0.005)
        

        parser.add_argument('--gan_mode', type = str, default = 'vanilla')
        parser.add_argument('--dis_mode', type = str, default = 'basic')
        parser.add_argument('--ftm_mode', type = str, default = 'discriminator')

        parser.add_argument('--lambda_DIS', type = float, default = 1.0)
        parser.add_argument('--lambda_AUX', type = float, default = 1.0)
        parser.add_argument('--lambda_ADV', type = float, default = 1.0)
        parser.add_argument('--lambda_SIM', type = float, default = 1.0)
        parser.add_argument('--lambda_IDT', type = float, default = 1.0)
        parser.add_argument('--lambda_FTM', type = float, default = 1.0)

        self.initialized_defense = True
        self.parser = parser
        return self.parser

    def gather_options(self):
        if not self.initialized_base:
            parser = self.parser
        parser = self.initialize_base(parser)

        opt, unknown = parser.parse_known_args()
        self.parser = parser
        return opt

    def parse_attack(self, save = False):
        parser = self.initialize_attack(self.parser)
        return self.opt

    def parse_defense(self, save = False):
        parser = self.initialize_defense(self.parser)
        return self.opt

    def parse_base(self, save = False):
        opt = self.gather_options()
        #self.print_options(opt)
        self.opt = opt
        return self.opt

    def print_options(self, opt):
        message = ''
        message += '----------------------------Options--------------------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default = self.parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '-----------------------------End-----------------------------\n'
        print(message)

    def save_options(self, opt):
        message = ''
        message += '----------------------------Options--------------------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default = self.parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '-----------------------------End-----------------------------\n'

        path = './saved_model/{}'.format(opt.now)
        util.check_dir(path)
        with open(os.path.join(path, 'option.txt'), 'w') as file:
            file.write(message)
    
