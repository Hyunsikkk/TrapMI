import torch
import model
import util
import time
import attack
import numpy as np
from option.base_option import BaseOption

Goal = 'Attack'   # Test or Attack

# Setting - System
now = time.strftime('%Y%m%d_%H%M%S')

# Setting - Model
pretrained_model = True

saved_time = 'yale_original_resnet_3(3)'
saved_epoch = 0
saved_acc = 0.9500

model_name = 'resnet'   # basicnet or resnet or vgg
batch_size = 64
dataset = 'yale'    #mnist or emnist or vggface2
img_size = 64
ncf = 64
ks = 3
ss = 1
split_point = 3

# Setting - Defense
trapmi_train = False
trapmi_test = False
defense_name = None      # None or NoPeekNN or DP or TrapMI
target_dataset = 'yale'     # mnist or emnist or vggface2
input_nc = 1
output_nc = 1
n_layers_D = 7             # mnist : 5  yale : 7
ngf = 64
ndf = 64
pool_size = 0
gan_lr = 0.001
dis_lr = 0.001
gan_mode = 'resnet'
dis_mode = 'n_layers'
ftm_mode = 'vgg16'

# Setting - Attacker
attack_model = 'basicattacker'
attack_epoch = 100
attack_batch_size = 64
attack_dataset = 'yale'
attack_before_AG = False

#Parse Base Option
option = BaseOption()
opt = option.parse_base()
opt.now = now
opt.pretrained_model = pretrained_model
opt.model_name = model_name
opt.batch_size = batch_size
opt.dataset = dataset
opt.img_size = img_size
opt.ncf = ncf
opt.ks = ks
opt.ss = ss
opt.split_point = split_point
opt.a, opt.num_channel, opt.num_class = util.network_param(opt.dataset)

# Parse Attack Option
if Goal == 'Attack':
    opt = option.parse_attack()
    opt.attack_model = attack_model
    opt.attack_epoch = attack_epoch
    opt.attack_batch_size = attack_batch_size
    opt.attack_dataset = attack_dataset
    opt.attack_before_AG = attack_before_AG

if defense_name != 'None':
    opt = option.parse_defense()
    opt.pretrained_defenes = True
    opt.defense_name = defense_name
    opt.target_dataset = target_dataset
    opt.trapmi_train = trapmi_train
    opt.trapmi_test = trapmi_test
    opt.input_nc = input_nc
    opt.output_nc = output_nc
    opt.ngf = ngf
    opt.ndf = ndf
    opt.pool_size = pool_size
    opt.gan_lr = gan_lr
    opt.dis_lr = dis_lr
    opt.n_layers_D = n_layers_D

    opt.gan_mode = gan_mode
    opt.dis_mode = dis_mode
    opt.ftm_mode = ftm_mode

BaseOption().print_options(opt)
BaseOption().save_options(opt)

# Data Loading
data = util.dataloader(opt)
train_img, train_lbl, test_img, test_lbl = data.train_img, data.train_lbl, data.test_img, data.test_lbl
if opt.defense_name == 'TrapMI':
    target_img = data.load_target('/home/nhs/Image_set')
else:
    target_img = 0

if Goal == 'Attack':
    attack_img = data.load_attack('/home/nhs/Image_set')

# Split Learning
model_init = model.modelloader(opt)
client = model_init.client
server = model_init.server
splitnn = model_init.splitnn

#model.modeltester(opt, splitnn, test_img, test_lbl, acc)
#model.modelanalyzer(opt, splitnn, test_img, test_lbl, acc)

# Model Inversion Attack

attack_init = attack.attackloader(opt)
attacker_model = attack_init.attacker_model
target_splitnn, AG = attack_init.targetloader(splitnn, saved_time, saved_epoch, saved_acc)
attacker = attack.attacktrainer(opt, AG, attacker_model, target_splitnn, attack_img)
tester = attacker.test(AG, train_img, train_lbl, test_img, test_lbl, target_img)
