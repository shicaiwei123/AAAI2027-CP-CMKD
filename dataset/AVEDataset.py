import os
import pickle
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class AVEDataset(Dataset):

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
        classes = []

        self.data_root = getattr(args, 'data_root', None) or 'datasets/ave/AVE_Dataset'
        self.visual_feature_path = getattr(args, 'visual_path', None) or self.data_root
        self.audio_feature_path = getattr(args, 'audio_path', None) or self.data_root + '/Audio-1004-SE'

        self.train_txt = os.path.join(self.data_root, 'trainSet.txt')
        self.test_txt = os.path.join(self.data_root, 'testSet.txt')
        self.val_txt = os.path.join(self.data_root, 'valSet.txt')

        if mode == 'train':
            txt_file = self.train_txt
        elif mode == 'test':
            txt_file = self.test_txt
        else:
            txt_file = self.val_txt

        # Build class dict from test set (all classes appear in test)
        with open(self.test_txt, 'r') as f1:
            files = f1.readlines()
            for item in files:
                item = item.split('&')
                if item[0] not in classes:
                    classes.append(item[0])
        class_dict = {}
        for i, c in enumerate(classes):
            class_dict[c] = i

        # Load data
        with open(txt_file, 'r') as f2:
            files = f2.readlines()
            for item in files:
                item = item.split('&')
                audio_path = os.path.join(self.audio_feature_path, item[1] + '.pkl')
                visual_path = os.path.join(self.visual_feature_path,
                                           'Image-{:02d}-FPS-SE'.format(self.args.fps), item[1])

                if os.path.exists(audio_path) and os.path.exists(visual_path):
                    # Skip empty/corrupted pkl files (spectrogram must be > 1KB)
                    if os.path.getsize(audio_path) < 1000:
                        continue
                    if audio_path not in self.audio:
                        self.image.append(visual_path)
                        self.audio.append(audio_path)
                        self.label.append(class_dict[item[0]])
                else:
                    continue

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):

        # audio - load pre-computed spectrogram (Audio-1004-SE pkl)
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
        image_samples = os.listdir(self.image[idx])
        image_samples.sort()
        available_index = np.arange(1, len(image_samples)) if len(image_samples) > 1 else np.array([0])
        if self.mode == 'train':
            select_pos = np.random.choice(np.arange(len(available_index)), size=self.args.num_frame,
                                          replace=len(available_index) < self.args.num_frame)
            select_pos.sort()
        else:
            select_pos = self._get_center_indices(len(available_index), self.args.num_frame)
        select_index = available_index[select_pos]
        images = torch.zeros((self.args.num_frame, 3, 224, 224))
        for i in range(self.args.num_frame):
            img_path = os.path.join(self.image[idx], image_samples[int(select_index[i])])
            img = Image.open(img_path).convert('RGB')
            img = transform(img)
            images[i] = img
        images = torch.permute(images, (1, 0, 2, 3))

        # label
        label = self.label[idx]

        return spectrogram, images, label
