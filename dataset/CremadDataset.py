import copy
import csv
import os
import pickle
import time
import librosa
import numpy as np
from scipy import signal
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import pdb
import random


# class CremadDataset(Dataset):

#     def __init__(self, args, mode='train'):
#         self.args = args
#         self.image = []
#         self.audio = []
#         self.label = []
#         self.mode = mode

#         self.data_root = './data/'
#         class_dict = {'NEU':0, 'HAP':1, 'SAD':2, 'FEA':3, 'DIS':4, 'ANG':5}

#         self.visual_feature_path = 'datasets/cremad/CREMA-D'
#         self.audio_feature_path = 'datasets/cremad/CREMA-D/Audio-299'

#         self.train_csv = os.path.join(self.data_root, args.dataset + '/train.csv')
#         self.test_csv = os.path.join(self.data_root, args.dataset + '/test.csv')

#         if mode == 'train':
#             csv_file = self.train_csv
#         else:
#             csv_file = self.test_csv
 
#         with open(csv_file, encoding='UTF-8-sig') as f2:
#             csv_reader = csv.reader(f2)
#             for item in csv_reader:
#                 audio_path = os.path.join(self.audio_feature_path, item[0] + '.pkl')
#                 visual_path = os.path.join(self.visual_feature_path, 'Image-01-FPS', item[0])

#                 if os.path.exists(audio_path) and os.path.exists(visual_path):
#                     self.image.append(visual_path)
#                     self.audio.append(audio_path)
#                     self.label.append(class_dict[item[1]])
#                 else:
#                     continue


#     def __len__(self):
#         return len(self.image)

#     def __getitem__(self, idx):

#         spectrogram = pickle.load(open(self.audio[idx], 'rb'))

#         if self.mode == 'train':
#             transform = transforms.Compose([
#                 transforms.RandomResizedCrop(224),
#                 transforms.RandomHorizontalFlip(),
#                 transforms.ToTensor(),
#                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#             ])
#         else:
#             transform = transforms.Compose([
#                 transforms.Resize(size=(224, 224)),
#                 transforms.ToTensor(),
#                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#             ])

#         # Visual
#         image_samples = sorted(os.listdir(self.image[idx]))
#         file_num = len(image_samples)
#         pick_num = 1
#         seg = int(file_num/pick_num)
#         select_index = []

#         for i in range(pick_num):
#             if self.mode == 'train':
#                 index = random.randint(i*seg , i*seg + seg - 1)
#             else:
#                 index = i*seg + int(seg/2)
#             select_index.append(index)

#         images = torch.zeros((1, 3, 224, 224))
        
#         for i,n in enumerate(select_index):
#             # img = Image.open(os.path.join(self.image[idx], image_samples[i])).convert('RGB')
#             img = Image.open(os.path.join(self.image[idx], image_samples[n])).convert('RGB')
#             img = transform(img)
#             images[i] = img

#         images = torch.permute(images, (1,0,2,3))

#         # label
#         label = self.label[idx]

#         return spectrogram, images, label




class CremadDataset(Dataset):

    @staticmethod
    def _get_center_indices(num_candidates, num_select):
        if num_candidates <= 0:
            return np.zeros((num_select,), dtype=np.int64)
        if num_candidates >= num_select:
            start = max((num_candidates - num_select) // 2, 0)
            return np.arange(start, start + num_select, dtype=np.int64)
        indices = np.arange(num_candidates, dtype=np.int64)
        pad = np.full((num_select - num_candidates,), num_candidates - 1, dtype=np.int64)
        return np.concatenate([indices, pad], axis=0)

    def __init__(self, args, mode='train'):
        self.args = args
        self.image = []
        self.audio = []
        self.label = []
        self.mode = mode

        self.data_root = './data/'
        class_dict = {'NEU': 0, 'HAP': 1, 'SAD': 2, 'FEA': 3, 'DIS': 4, 'ANG': 5}

        self.visual_feature_path = getattr(args, 'visual_path', 'datasets/cremad/CREMA-D')
        self.audio_feature_path = getattr(args, 'audio_path', 'datasets/cremad/CREMA-D/Audio-299')

        self.train_csv = os.path.join(self.data_root, args.dataset + '/train.csv')
        self.test_csv = os.path.join(self.data_root, args.dataset + '/test.csv')

        if mode == 'train':
            csv_file = self.train_csv
        else:
            csv_file = self.test_csv

        with open(csv_file, encoding='UTF-8-sig') as f2:
            csv_reader = csv.reader(f2)
            for item in csv_reader:
                audio_path = os.path.join(self.audio_feature_path, item[0] + '.pkl')  # 预计算频谱 pkl
                visual_path = os.path.join(self.visual_feature_path, 'Image-{:02d}-FPS'.format(self.args.fps),
                                           item[0])  # 包含多个image

                if os.path.exists(audio_path) and os.path.exists(visual_path):
                    self.image.append(visual_path)
                    self.audio.append(audio_path)
                    self.label.append(class_dict[item[1]])
                else:
                    continue

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):

        # audio - load pre-computed spectrogram (Audio-299 pkl)
        spectrogram = pickle.load(open(self.audio[idx], 'rb'))
        # shape: (257, 1004) for 10s audio

        if self.mode == 'train':
            transform = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(size=(224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        # Visual
        # origin
        # image_samples = os.listdir(self.image[idx])
        # images = torch.zeros((self.args.fps, 3, 224, 224))
        # for i in range(self.args.fps):
        #     img = Image.open(os.path.join(self.image[idx], image_samples[i])).convert('RGB')
        #     bt = time.time()
        #     img = transform(img)
        #     et = time.time()
        #     # print(et-bt)
        #     images[i] = img

        # revise
        image_samples = os.listdir(self.image[idx])
        image_samples.sort()
        available_index = np.arange(1, len(image_samples)) if len(image_samples) > 1 else np.array([0])
        if self.mode == 'train':
            select_pos = np.random.choice(np.arange(len(available_index)), size=self.args.fps,
                                          replace=len(available_index) < self.args.fps)
            select_pos.sort()
        else:
            select_pos = self._get_center_indices(len(available_index), self.args.fps)
        select_index = available_index[select_pos]
        images = torch.zeros((self.args.fps, 3, 224, 224))
        for i in range(self.args.fps):
            img = Image.open(os.path.join(self.image[idx], image_samples[int(select_index[i])])).convert('RGB')
            bt = time.time()
            img = transform(img)
            et = time.time()
            # print(et-bt)
            images[i] = img
        images = torch.permute(images, (1, 0, 2, 3))

        # label
        label = self.label[idx]

        # print(images.shape)

        return spectrogram, images, label
