import copy
import csv
import os
import pickle
import librosa
from scipy import signal
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import random
import time
from PIL import Image, ImageFilter
import pdb
import glob
import numpy as np
import time


def listdir_nohidden(path):
    return glob.glob(os.path.join(path, '*'))


class KSDataset(Dataset):
    def __init__(self, args, mode='train', data_path=None):
        super().__init__()

        if data_path is None:
            data_path = getattr(args, 'data_root', None)
            if data_path is None:
                data_path = 'datasets/ks/kinect_sound'

        class_file = os.path.join(os.path.dirname(__file__), 'data', 'KineticSound', 'class.txt')

        f = open(class_file)
        data = f.readline()
        class_list = data.split(',')
        for i in range(len(class_list)):
            if ' ' in class_list[i]:
                class_name = class_list[i].split(' ')
                if class_name[0] == '':
                    class_name = class_name[1:len(class_name)]
                class_name = '_'.join(class_name)
                class_list[i] = class_name
        class_list = [c.strip().replace(' ', '_') for c in class_list]
        f.close()

        self.args = args
        label = range(len(class_list))
        data_dict = zip(class_list, label)
        data_dict = dict(data_dict)

        self.mode = mode
        if self.mode == 'train':
            visual_data_path = os.path.join(data_path, 'visual', 'train_img/Image-01-FPS')
            audio_data_path = os.path.join(data_path, 'audio', 'train')
        elif self.mode == 'test':
            visual_data_path = os.path.join(data_path, 'visual', 'val_img/Image-01-FPS')
            audio_data_path = os.path.join(data_path, 'audio', 'test')

        self.data_label = []
        self.video_path_list = []
        self.audio_path_list = []

        for class_name in class_list:
            visual_class_path = os.path.join(visual_data_path, class_name)
            audio_class_path = os.path.join(audio_data_path, class_name)

            for video in sorted(os.listdir(visual_class_path)):
                video_path = os.path.join(visual_class_path, video)
                audio_path = os.path.join(audio_class_path, video + '.wav')
                if not os.path.isfile(audio_path) or len(listdir_nohidden(video_path)) < 3:
                    continue
                self.video_path_list.append(video_path)
                self.audio_path_list.append(audio_path)
                self.data_label.append(data_dict[class_name])

    def __len__(self):
        return len(self.data_label)

    def __getitem__(self, idx):
        sample, rate = librosa.load(self.audio_path_list[idx], sr=16000, mono=True)
        while len(sample) / rate < 10.:
            sample = np.tile(sample, 2)

        start_point = random.randint(a=0, b=rate * 5)
        new_sample = sample[start_point:start_point + rate * 5]
        new_sample[new_sample > 1.] = 1.
        new_sample[new_sample < -1.] = -1.

        spectrogram = librosa.stft(new_sample, n_fft=256, hop_length=128)
        spectrogram = np.log(np.abs(spectrogram) + 1e-7)
        spectrogram = np.transpose(spectrogram, (1, 0))
        spectrogram = np.transpose(spectrogram, (1, 0))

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

        use_frames = getattr(self.args, 'num_frame', 1)
        image_samples = listdir_nohidden(self.video_path_list[idx])

        if self.mode == 'train':
            if len(image_samples) > use_frames:
                select_index = np.random.choice(len(image_samples), size=use_frames, replace=False)
            else:
                select_index = np.arange(len(image_samples))
        else:
            if len(image_samples) > use_frames:
                seg = len(image_samples) // use_frames
                select_index = [min(i * seg + seg // 2, len(image_samples) - 1) for i in range(use_frames)]
            else:
                select_index = np.arange(len(image_samples))

        select_index.sort()
        images = torch.zeros((use_frames, 3, 224, 224))
        for i in range(use_frames):
            try:
                img = Image.open(image_samples[select_index[i]]).convert('RGB')
            except Exception as e:
                print(e)
                print(image_samples[select_index[i]])
                continue
            img = transform(img)
            images[i] = img

        images = torch.permute(images, (1, 0, 2, 3))
        label = self.data_label[idx]
        return spectrogram, images, label
