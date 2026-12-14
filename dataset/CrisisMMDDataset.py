import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CrisisMMDDataset(Dataset):
    DATASET_VARIANTS = {
        'all': {
            'default_split_root': os.path.join(
                'datasets/mmd/CrisisMMD_v2.0',
                'crisismmd_datasplit_all',
                'crisismmd_datasplit_all',
            ),
            'labels_by_task': {
                'humanitarian': [
                    'affected_individuals',
                    'infrastructure_and_utility_damage',
                    'injured_or_dead_people',
                    'missing_or_found_people',
                    'rescue_volunteering_or_donation_effort',
                    'vehicle_damage',
                    'other_relevant_information',
                    'not_humanitarian',
                ],
                'informative': [
                    'informative',
                    'not_informative',
                ],
            },
            'filename_by_task': {
                'humanitarian': 'task_humanitarian_text_img_{}.tsv',
                'informative': 'task_informative_text_img_{}.tsv',
            },
        },
        'agreed_label': {
            'default_split_root': 'datasets/mmd/CrisisMMD_v2.0/agreed_label',
            'labels_by_task': {
                'humanitarian': [
                    'rescue_volunteering_or_donation_effort',
                    'not_humanitarian',
                    'affected_individuals',
                    'infrastructure_and_utility_damage',
                    'other_relevant_information',
                ],
                'informative': [
                    'informative',
                    'not_informative',
                ],
            },
            'filename_by_task': {
                'humanitarian': 'task_humanitarian_text_img_agreed_lab_{}.tsv',
                'informative': 'task_informative_text_img_agreed_lab_{}.tsv',
            },
        },
    }

    SPLIT_NAME_MAP = {
        'train': 'train',
        'dev': 'dev',
        'val': 'dev',
        'test': 'test',
    }

    def __init__(self, args, split='train', tokenizer=None):
        super().__init__()
        self.args = args
        self.split = split
        self.tokenizer = tokenizer
        self.task = args.task
        self.data_root = getattr(args, 'data_root', None) or 'datasets/mmd/CrisisMMD_v2.0'
        self.split_variant = getattr(args, 'split_variant', 'all')
        self.split_root = getattr(args, 'split_root', None)
        self.max_length = getattr(args, 'max_length', 128)
        self.max_samples = getattr(args, 'max_samples', None)

        if self.split_variant not in self.DATASET_VARIANTS:
            raise ValueError(
                'Unsupported CrisisMMD split_variant: {}. Expected one of {}'.format(
                    self.split_variant,
                    sorted(self.DATASET_VARIANTS.keys()),
                )
            )
        variant_config = self.DATASET_VARIANTS[self.split_variant]

        if self.task not in variant_config['labels_by_task']:
            raise ValueError('Unsupported CrisisMMD task: {}'.format(self.task))
        if self.SPLIT_NAME_MAP.get(split) is None:
            raise ValueError('Unsupported split: {}'.format(split))
        if tokenizer is None:
            raise ValueError('CrisisMMDDataset requires a tokenizer instance')

        self.label_names = list(variant_config['labels_by_task'][self.task])
        self.label2id = {name: idx for idx, name in enumerate(self.label_names)}
        self.id2label = {idx: name for name, idx in self.label2id.items()}

        split_name = self.SPLIT_NAME_MAP[split]
        split_root = self.split_root or variant_config['default_split_root']
        filename = variant_config['filename_by_task'][self.task].format(split_name)
        tsv_path = os.path.join(split_root, filename)
        if not os.path.exists(tsv_path):
            raise FileNotFoundError('CrisisMMD split file not found: {}'.format(tsv_path))
        self.tsv_path = tsv_path

        df = pd.read_csv(tsv_path, sep='\t')
        required = ['tweet_text', 'image', 'label']
        missing_cols = [col for col in required if col not in df.columns]
        if missing_cols:
            raise ValueError('Missing required columns {} in {}'.format(missing_cols, tsv_path))

        self.samples = []
        for row in df.itertuples(index=False):
            label_name = str(row.label).strip()
            if label_name not in self.label2id:
                continue

            text = str(row.tweet_text).strip()
            image_rel = str(row.image).strip()
            if not text or text.lower() == 'nan' or not image_rel or image_rel.lower() == 'nan':
                continue

            image_path = os.path.join(self.data_root, image_rel)
            if not os.path.exists(image_path):
                continue

            self.samples.append(
                {
                    'text': text,
                    'image_path': image_path,
                    'label': self.label2id[label_name],
                    'label_name': label_name,
                }
            )

        if self.max_samples is not None:
            self.samples = self.samples[:self.max_samples]

        self.transform = self._build_transform(split)

    def _build_transform(self, split):
        if split == 'train':
            return transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        encoded = self.tokenizer(
            sample['text'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )

        image = Image.open(sample['image_path']).convert('RGB')
        image = self.transform(image)

        return (
            encoded['input_ids'].squeeze(0),
            encoded['attention_mask'].squeeze(0),
            image,
            sample['label'],
        )
