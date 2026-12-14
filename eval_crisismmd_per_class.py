import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from dataset.CrisisMMDDataset import CrisisMMDDataset
from models.crisis_models import ImageClassifier, TextClassifier

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

try:
    from transformers import AutoTokenizer
except Exception as exc:  # pragma: no cover
    AutoTokenizer = None
    TOKENIZER_IMPORT_ERROR = exc
else:
    TOKENIZER_IMPORT_ERROR = None


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--mode', default='unimodal', choices=['unimodal', 'fd'])
    parser.add_argument('--modality', choices=['text', 'visual'])
    parser.add_argument('--task', default='humanitarian', choices=['humanitarian', 'informative'])
    parser.add_argument('--data_root', default='datasets/mmd/CrisisMMD_v2.0')
    parser.add_argument('--split_variant', default='all', choices=['all', 'agreed_label'])
    parser.add_argument('--split_root', default=None)
    parser.add_argument('--bert_model_name', default='bert-base-uncased')
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--text_pooling', default='mean', choices=['mean', 'last_token'])
    parser.add_argument('--embed_dim', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--text_dropout', type=float, default=0.0)
    parser.add_argument('--visual_dropout', type=float, default=0.0)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--pretrained_visual', action='store_true')
    return parser.parse_args()


def build_tokenizer(args):
    if AutoTokenizer is None:
        raise ImportError(
            'transformers tokenizer is unavailable: {}'.format(TOKENIZER_IMPORT_ERROR)
        )
    return AutoTokenizer.from_pretrained(args.bert_model_name)


def build_model(args, num_classes, modality):
    if modality == 'text':
        return TextClassifier(args, num_classes)
    return ImageClassifier(args, num_classes)


def empty_stats(label_names):
    return {
        'correct': [0 for _ in label_names],
        'total': [0 for _ in label_names],
    }


def finalize_stats(label_names, stats):
    per_class = []
    overall_correct = sum(stats['correct'])
    overall_total = sum(stats['total'])
    for idx, name in enumerate(label_names):
        total = stats['total'][idx]
        correct = stats['correct'][idx]
        acc = correct / total if total else 0.0
        per_class.append(
            {
                'class_index': idx,
                'class_name': name,
                'correct': correct,
                'total': total,
                'accuracy': acc,
            }
        )
    return {
        'overall_accuracy': overall_correct / max(overall_total, 1),
        'per_class': per_class,
    }


def evaluate_per_class_unimodal(args, model, dataloader, device, label_names):
    stats = empty_stats(label_names)
    model.eval()
    with torch.no_grad():
        for input_ids, attention_mask, image, label in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            image = image.to(device)
            label = label.to(device)
            if args.modality == 'text':
                _, logits = model(input_ids, attention_mask)
            else:
                _, logits = model(image)
            pred = torch.argmax(logits, dim=1)
            for y_true, y_pred in zip(label.tolist(), pred.tolist()):
                stats['total'][y_true] += 1
                if y_true == y_pred:
                    stats['correct'][y_true] += 1

    result = finalize_stats(label_names, stats)
    result['mode'] = 'unimodal'
    result['modality'] = args.modality
    return result


def evaluate_per_class_fd(text_model, visual_model, dataloader, device, label_names):
    text_model.eval()
    visual_model.eval()
    text_stats = empty_stats(label_names)
    visual_stats = empty_stats(label_names)
    with torch.no_grad():
        for input_ids, attention_mask, image, label in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            image = image.to(device)
            label = label.to(device)

            _, text_logits = text_model(input_ids, attention_mask)
            _, visual_logits = visual_model(image)
            text_pred = torch.argmax(text_logits, dim=1)
            visual_pred = torch.argmax(visual_logits, dim=1)

            for y_true, y_text, y_visual in zip(label.tolist(), text_pred.tolist(), visual_pred.tolist()):
                text_stats['total'][y_true] += 1
                visual_stats['total'][y_true] += 1
                if y_true == y_text:
                    text_stats['correct'][y_true] += 1
                if y_true == y_visual:
                    visual_stats['correct'][y_true] += 1

    return {
        'mode': 'fd',
        'text': finalize_stats(label_names, text_stats),
        'visual': finalize_stats(label_names, visual_stats),
    }


def main():
    args = get_args()
    args.use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda:{}'.format(args.gpu) if args.use_cuda else 'cpu')

    tokenizer = build_tokenizer(args)
    dataset = CrisisMMDDataset(args, split='test', tokenizer=tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.use_cuda,
    )

    checkpoint = torch.load(args.checkpoint, map_location='cpu')

    if args.mode == 'unimodal':
        if args.modality is None:
            raise ValueError('--modality is required when --mode unimodal')
        model = build_model(args, len(dataset.label_names), args.modality).to(device)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        result = evaluate_per_class_unimodal(args, model, dataloader, device, dataset.label_names)
    else:
        text_model = build_model(args, len(dataset.label_names), 'text').to(device)
        visual_model = build_model(args, len(dataset.label_names), 'visual').to(device)
        text_model.load_state_dict(checkpoint['text_student'])
        visual_model.load_state_dict(checkpoint['visual_student'])
        result = evaluate_per_class_fd(text_model, visual_model, dataloader, device, dataset.label_names)

    result['label_names'] = dataset.label_names
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
