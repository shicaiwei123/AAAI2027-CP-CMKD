import argparse
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.KSDataset import KSDataset
from models.basic_model import AClassifier, VClassifier


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_names():
    with open('dataset/data/KineticSound/class.txt', encoding='utf-8') as handle:
        names = handle.readline().split(',')
    return [name.strip().replace(' ', '_') for name in names]


def load_model(model, checkpoint_path, state_key, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if state_key not in checkpoint:
        raise KeyError('{} does not contain {}'.format(checkpoint_path, state_key))
    model.load_state_dict(checkpoint[state_key])
    model.to(device).eval()
    return model


def update_counts(logits, labels, correct, total):
    predictions = logits.argmax(dim=1)
    for label, prediction in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
        total[label] += 1
        correct[label] += int(label == prediction)


def summarize(names, correct, total):
    count = sum(total)
    overall = sum(correct) / count if count else 0.0
    per_class = []
    for index, name in enumerate(names):
        accuracy = correct[index] / total[index] if total[index] else 0.0
        per_class.append({
            'class_index': index,
            'label': name,
            'correct': correct[index],
            'total': total[index],
            'accuracy': accuracy,
        })
    return {'overall': overall, 'per_class': per_class}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--audio_teacher_path', required=True)
    parser.add_argument('--visual_teacher_path', required=True)
    parser.add_argument('--exp_dir')
    parser.add_argument('--output_json', required=True)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--num_frame', type=int, default=3)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    args = parser.parse_args()

    setup_seed(args.random_seed)
    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda:{}'.format(args.gpu) if use_cuda else 'cpu')
    model_args = SimpleNamespace(dataset='KINECTSOUND', embed_dim=512)
    dataset_args = SimpleNamespace(dataset='KINECTSOUND', num_frame=args.num_frame)
    dataset = KSDataset(dataset_args, mode='test', data_path=args.data_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=False,
    )

    models = {
        'audio_teacher': (
            load_model(AClassifier(model_args), args.audio_teacher_path, 'model', device),
            'audio',
        ),
        'visual_teacher': (
            load_model(VClassifier(model_args), args.visual_teacher_path, 'model', device),
            'visual',
        ),
    }
    if args.exp_dir:
        models['audio_student'] = (
            load_model(
                AClassifier(model_args),
                os.path.join(args.exp_dir, 'best_audio.pt'),
                'audio_student',
                device,
            ),
            'audio',
        )
        models['visual_student'] = (
            load_model(
                VClassifier(model_args),
                os.path.join(args.exp_dir, 'best_visual.pt'),
                'visual_student',
                device,
            ),
            'visual',
        )

    names = class_names()
    counters = {
        name: {'correct': [0] * len(names), 'total': [0] * len(names)}
        for name in models
    }
    with torch.no_grad():
        for spec, image, labels in loader:
            spec = spec.to(device)
            image = image.to(device)
            labels = labels.to(device)
            batch_size = labels.shape[0]
            for name, (model, modality) in models.items():
                if modality == 'audio':
                    _, logits = model(spec.unsqueeze(1).float())
                else:
                    _, logits = model(image.float(), batch_size)
                update_counts(
                    logits,
                    labels,
                    counters[name]['correct'],
                    counters[name]['total'],
                )

    result = {
        'config': vars(args),
        'num_samples': len(dataset),
        'metrics': {
            name: summarize(names, values['correct'], values['total'])
            for name, values in counters.items()
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
