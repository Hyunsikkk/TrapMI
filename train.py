import torch
import model
import util
import time
import numpy as np
from option.base_option import BaseOption

Goal = 'Train'

# Setting - System
now = time.strftime('%Y%m%d_%H%M%S')

# Setting - Model
pretrained_model = False
saved_time = '20230412_132647_MNIST_trapmi_basic_2'
saved_epoch = 14
saved_acc = 1.0000

model_name = 'resnet'
num_epochs = 15    # 15 or 20
batch_size = 64    # 64
dataset = 'mnist'   # mnist or yale
img_size = 64     # mnist : 28  yale : 64
ncf = 64
ks = 3
ss = 1
split_point = 2    # 1 or 2 or 3

# Setting - Defense
trapmi_train = False
trapmi_test = False
pretrained_defense = False
defense_name = 'Noise'       # None or Noise or TrapMI or DP or NoPeekNN
target_dataset = 'mnist'   # mnist or emnist or vggface2 or yale
input_nc = 1
output_nc = 1
n_layers_D = 5            # mnist : 5  yale : 7
ngf = 64
ndf = 64
pool_size = 0
gan_lr = 0.001
dis_lr = 0.001
ag_epoch = 150                # 80 or 150
gan_mode = 'resnet'          # resnet or unet_128
dis_mode = 'n_layers'       # n_layers
ftm_mode = 'vgg16'          # discriminator or vgg16    # FeaTure Matching

# Setting - Defense (Loss's Lambda)
lambda_ADV = 1.0
lambda_AUX = 1.5
lambda_DIS = 1.0
lambda_SIM = 1.5
lambda_IDT = 1.0
lambda_FTM = 0.0

# Parse Base Option
option = BaseOption()
opt = option.parse_base()
opt.now = now
opt.pretrained_model = pretrained_model
opt.model_name = model_name
opt.num_epochs = num_epochs
opt.batch_size = batch_size
opt.dataset = dataset
opt.img_size = img_size
opt.ncf = ncf
opt.ks = ks
opt.ss = ss
opt.split_point = split_point
opt.a, opt.num_channel, opt.num_class = util.network_param(opt.dataset)

# Parse Defense Option
if defense_name != 'None':
    opt = option.parse_defense()
    opt.pretrained_defense = pretrained_defense
    opt.defense_name = defense_name
    opt.target_dataset = target_dataset
    opt.trapmi_train = trapmi_train
    opt.trapmi_test = trapmi_test
    opt.input_nc = input_nc
    opt.output_nc = output_nc
    opt.ngf = ngf
    opt.ndf = ndf
    opt.pool_size = pool_size
    opt.n_layers_D = n_layers_D
    opt.ag_epoch = ag_epoch
    opt.gan_lr = gan_lr
    opt.dis_lr = dis_lr

    opt.gan_mode = gan_mode
    opt.dis_mode = dis_mode
    opt.ftm_mode = ftm_mode

    opt.lambda_DIS = lambda_DIS
    opt.lambda_AUX = lambda_AUX
    opt.lambda_ADV = lambda_ADV
    opt.lambda_SIM = lambda_SIM
    opt.lambda_IDT = lambda_IDT
    opt.lambda_FTM = lambda_FTM

BaseOption().print_options(opt)
BaseOption().save_options(opt)

# Data Loading
data = util.dataloader(opt)
train_img, train_lbl, test_img, test_lbl = data.train_img, data.train_lbl, data.test_img, data.test_lbl
if opt.trapmi_train:
    target_img = data.load_target('/home/nhs/Image_set')
else:
    target_img = 0

print('Train : ', np.shape(train_img))
print('Test  : ', np.shape(test_img))

# Split Learning
model_init = model.modelloader(opt)
client = model_init.client
server = model_init.server
splitnn = model_init.splitnn

if opt.pretrained_model:
    model.modeltester(opt, splitnn, train_img, train_lbl, test_img, test_lbl, target_img, saved_time, saved_epoch, saved_acc)
else:
    model.modeltrainer(opt, splitnn, train_img, train_lbl, test_img, test_lbl, target_img)

