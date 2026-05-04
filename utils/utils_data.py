import os
import cv2
import sys
import idx2numpy
import numpy as np
import albumentations as A
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.realpath(__file__)))


def generate_npfile(opt, path):
    img_size = opt.img_size
    train_size = opt.train_size
    test_size = opt.test_size

    x = np.empty((0, 3, img_size, img_size))
    y = np.empty(0)
    classes = opt.classes

class dataloader():
    def __init__(self, opt):
        self.opt = opt
        if opt.dataset == 'mnist':
            self.train_img, self.train_lbl, self.test_img, self.test_lbl = self.load_mnist('/home/nhs/Image_set/MNIST')
        elif opt.dataset == 'emnist':
            self.train_img, self.train_lbl, self.test_img, self.test_lbl = self.load_emnist('/home/nhs/Image_set/EMNIST')
        elif opt.dataset == 'vggface2':
            self.train_img, self.train_lbl, self.test_img, self.test_lbl = self.load_vggface2('/home/nhs/Image_set/VGG-Face2')
        elif opt.dataset == 'yale':
            self.train_img, self.train_lbl, self.test_img, self.test_lbl = self.load_yale('/home/nhs/Image_set/Yale')


    def load_mnist(self, path):
        train_img_path = os.path.join(path, 'train-images.idx3-ubyte')
        train_lbl_path = os.path.join(path, 'train-labels.idx1-ubyte')
        test_img_path = os.path.join(path, 't10k-images.idx3-ubyte')
        test_lbl_path = os.path.join(path, 't10k-labels.idx1-ubyte')

        train_img = np.repeat((idx2numpy.convert_from_file(train_img_path) / 255.)[..., np.newaxis], 1, -1)
        train_img = np.transpose(train_img, (0,3,1,2))[:40000]
        train_lbl = idx2numpy.convert_from_file(train_lbl_path)[:40000]

        test_img = np.repeat((idx2numpy.convert_from_file(test_img_path) / 255.)[..., np.newaxis], 1, -1)
        test_img = np.transpose(test_img, (0,3,1,2))
        test_lbl = idx2numpy.convert_from_file(test_lbl_path)

        return train_img, train_lbl, test_img, test_lbl

    def load_emnist(self, path):
        train_img_path = os.path.join(path, 'emnist-letters-train-images-idx3-ubyte')
        train_lbl_path = os.path.join(path, 'emnist-letters-train-labels-idx1-ubyte')
        test_img_path = os.path.join(path, 'emnist-letters-test-images-idx3-ubyte')
        test_lbl_path = os.path.join(path, 'emnist-letters-test-labels-idx1-ubyte')

        train_img = np.repeat((idx2numpy.convert_from_file(train_img_path) / 255.)[..., np.newaxis], 1, -1)
        train_img = np.transpose(train_img, (0,3,1,2))
        train_lbl = idx2numpy.convert_from_file(train_lbl_path) - 1

        test_img = np.repeat((idx2numpy.convert_from_file(test_img_path) / 255.)[..., np.newaxis], 1, -1)
        test_img = np.transpose(test_img, (0,3,1,2))
        test_lbl = idx2numpy.convert_from_file(test_lbl_path) - 1

        return train_img, train_lbl, test_img, test_lbl

    def load_yale(self, path):
        size = self.opt.img_size
        train_img_path = os.path.join(path, 'train_x.npy')
        train_lbl_path = os.path.join(path, 'train_y.npy')
        test_img_path = os.path.join(path, 'test_x.npy')
        test_lbl_path = os.path.join(path, 'test_y.npy')

        train_img_org = np.load(train_img_path)
        train_img = np.empty((0, 1, size, size))
        for i in train_img_org:
            img = np.expand_dims(np.expand_dims(cv2.resize(i, dsize = (size, size), interpolation = cv2.INTER_NEAREST), 0), 0)
            train_img = np.concatenate((train_img, img), axis = 0)    
        train_lbl = np.load(train_lbl_path).astype(np.int64)
        
        test_img_org = np.load(test_img_path)
        test_img = np.empty((0, 1, size, size))
        for i in test_img_org:
            img = np.expand_dims(np.expand_dims(cv2.resize(i, dsize = (size, size), interpolation = cv2.INTER_NEAREST), 0), 0)
            test_img = np.concatenate((test_img, img), axis = 0)
        test_lbl = np.load(test_lbl_path)
        
        train_index = np.where(np.isin(train_lbl, np.arange(self.opt.num_class)))
        test_index = np.where(np.isin(test_lbl, np.arange(self.opt.num_class)))
        train_img = train_img[train_index]
        train_lbl = train_lbl[train_index]
        test_img = test_img[test_index]
        test_lbl = test_lbl[test_index]

        sort_index = train_lbl.argsort()
        train_img = train_img[sort_index]
        train_lbl = train_lbl[sort_index]

        return train_img, train_lbl, test_img, test_lbl

    def load_vggface2(self, path):
        ''' # Save Numpy File
        class_list_path = os.path.join(path, 'data/52class.txt')
        folder_path = os.path.join(path, 'data/train')
        class_txt = open(class_list_path, 'r')
        class_list = []
        for c in class_txt:
            class_list.append(c.split()[0])
        
        train_img = np.empty((0, 3, 64, 64))
        train_lbl = np.empty(0)
        test_img = np.empty((0, 3, 64, 64))
        test_lbl = np.empty(0)
        for i, c in tqdm(enumerate(class_list)):
            class_path = os.path.join(folder_path, c)
            img_list = os.listdir(class_path)
            for j, d in enumerate(img_list):
                img = np.transpose(np.expand_dims(cv2.resize(cv2.imread(os.path.join(class_path, d)), (64, 64)) / 255., 0), (0,3,1,2))
                if j < 100:
                    test_img = np.concatenate((test_img, img), axis = 0)
                    test_lbl = np.append(test_lbl, i)
                else:
                    train_img = np.concatenate((train_img, img), axis = 0)
                    train_lbl = np.append(train_lbl, i)
        print(np.shape(train_img))
        print(np.shape(test_img))
        print(np.shape(train_lbl))
        print(np.shape(test_lbl))
        print(train_lbl)
        print(test_lbl)

        np.save(os.path.join(path, 'train_img'), train_img)
        np.save(os.path.join(path, 'train_lbl'), train_lbl)
        np.save(os.path.join(path, 'test_img'), test_img)
        np.save(os.path.join(path, 'test_lbl'), test_lbl)
        '''

        train_img = np.load(os.path.join(path, 'train_img.npy'))
        train_lbl = np.load(os.path.join(path, 'train_lbl.npy'))
        test_img = np.load(os.path.join(path, 'test_img.npy'))
        test_lbl = np.load(os.path.join(path, 'test_lbl.npy'))


        print(np.shape(train_img))
        print(np.shape(train_lbl))
        print(np.shape(test_img))
        print(np.shape(test_lbl))

        train_img = train_img[np.where(train_lbl < self.opt.num_class)]
        train_lbl = train_lbl[np.where(train_lbl < self.opt.num_class)]
        test_img = test_img[np.where(test_lbl < self.opt.num_class)]
        test_lbl = test_lbl[np.where(test_lbl < self.opt.num_class)]

        print(np.shape(train_img))
        print(np.shape(train_lbl))
        print(np.shape(test_img))
        print(np.shape(test_lbl))

        return train_img, train_lbl, test_img, test_lbl

    def load_target(self, path):
        size = self.opt.img_size
        if self.opt.target_dataset == 'emnist':
            img_path = os.path.join(path, 'EMNIST/emnist-letters-test-images-idx3-ubyte')
            lbl_path = os.path.join(path, 'EMNIST/emnist-letters-test-labels-idx1-ubyte')

            img = np.repeat((idx2numpy.convert_from_file(img_path) / 255.)[..., np.newaxis], 1, -1)
            img = np.transpose(img, (0,3,2,1))
            lbl = idx2numpy.convert_from_file(lbl_path) - 1

            letters_index = [3, 5, 7, 10, 12, 15, 17, 21, 22, 23] # d f h k m p r v w x
            targets = np.empty((0, 1, size, size))
            for i in letters_index:
                idx = np.where(lbl == i)[0][0]
                targets = np.concatenate((targets, np.expand_dims(img[idx], 0)))

            return targets

        elif self.opt.target_dataset == 'yale':
            img_path = os.path.join(path, 'Yale/target_x.npy')
            lbl_path = os.path.join(path, 'Yale/target_y.npy')

            img_org = np.load(img_path)
            img = np.empty((0, 1, size, size))
            for i in img_org:
                new = np.expand_dims(np.expand_dims(cv2.resize(i, dsize = (size, size), interpolation = cv2.INTER_NEAREST), 0), 0)
                img = np.concatenate((img, new), axis = 0)
            lbl = np.load(lbl_path)

            target_index = np.arange(self.opt.num_class)
            targets = np.empty((0, 1, size, size))
            for i in target_index:
                idx = np.where(lbl == i)[0][0]
                targets = np.concatenate((targets, np.expand_dims(img[idx], 0)))

            return targets

        else:
            raise NotImplementedError('Target dataset name [%s] is not recognized' % self.opt.target_dataset)

    def load_attack(self, path):
        size = self.opt.img_size
        if self.opt.attack_dataset == 'mnist':
            img_path = os.path.join(path, 'MNIST/train-images.idx3-ubyte')
            img = np.repeat((idx2numpy.convert_from_file(img_path) / 255.)[..., np.newaxis], 1, -1)
            attacks = np.transpose(img, (0,3,1,2))[40000:]

            return attacks

        elif self.opt.attack_dataset == 'emnist':
            img_path = os.path.join(path, 'EMNIST/emnist-letters-test-images-idx3-ubyte')
            lbl_path = os.path.join(path, 'EMNIST/emnist-letters-test-labels-idx1-ubyte')

            img = np.repeat((idx2numpy.convert_from_file(img_path) / 255.)[..., np.newaxis], 1, -1)
            img = np.transpose(img, (0,3,2,1))
            lbl = idx2numpy.convert_from_file(lbl_path) - 1
            
            letters_index = [0, 1, 2, 4, 6, 8, 9, 11, 13, 14, 16, 18, 19, 20]
            attacks = np.empty((0, 1, 28, 28))
            for i in letters_index:
                idx = np.where(lbl == i)[0][:50]
                attacks = np.concatenate((attacks, img[idx]), 0)

            return attacks

        elif self.opt.attack_dataset == 'yale':
            img_path = os.path.join(path, 'Yale/attack_x.npy')
            ibl_path = os.path.join(path, 'Yale/attack_y.npy')

            img_org = np.load(img_path)
            attacks = np.empty((0, 1, size, size))
            for i in img_org:
                new = np.expand_dims(np.expand_dims(cv2.resize(i, dsize = (size, size), interpolation = cv2.INTER_NEAREST), 0), 0)
                attacks = np.concatenate((attacks, new), axis = 0)

            #lbl = np.load(lbl_path)
            return attacks

