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
    parser.add_argument('--mode', required=True, choices=['unimodal', 'fd'])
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
    parser.add_argument('--text_dropout', type=float, default=0.1)
    parser.add_argument('--visual_dropout', type=float, default=0.2)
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


def evaluate_logits(logits, label):
    pred = torch.argmax(logits, dim=1)
    return (pred == label).sum().item(), label.numel()


def main():
    args = get_args()
    args.use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda:{}'.format(args.gpu) if args.use_cuda else 'cpu')

    tokenizer = build_tokenizer(args)
    dataset = CrisisMMDDataset(args, split='test', tokenizer=tokenizer)
    num_classes = len(dataset.label_names)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.use_cuda,
    )

    ckpt = torch.load(args.checkpoint, map_location='cpu')

    if args.mode == 'unimodal':
        if args.modality is None:
            raise ValueError('--modality is required for unimodal eval')
        model = TextClassifier(args, num_classes) if args.modality == 'text' else ImageClassifier(args, num_classes)
        model.load_state_dict(ckpt['model'])
        model.to(device)
        model.eval()
        correct = 0
        total = 0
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
                c, n = evaluate_logits(logits, label)
                correct += c
                total += n
        result = {
            'mode': args.mode,
            'modality': args.modality,
            'accuracy': correct / max(total, 1),
        }
    else:
        text_model = TextClassifier(args, num_classes).to(device)
        visual_model = ImageClassifier(args, num_classes).to(device)
        text_model.load_state_dict(ckpt['text_student'])
        visual_model.load_state_dict(ckpt['visual_student'])
        text_model.eval()
        visual_model.eval()
        text_correct = 0
        visual_correct = 0
        total = 0
        with torch.no_grad():
            for input_ids, attention_mask, image, label in dataloader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                image = image.to(device)
                label = label.to(device)
                _, text_logits = text_model(input_ids, attention_mask)
                _, visual_logits = visual_model(image)
                c_text, n = evaluate_logits(text_logits, label)
                c_visual, _ = evaluate_logits(visual_logits, label)
                text_correct += c_text
                visual_correct += c_visual
                total += n
        result = {
            'mode': args.mode,
            'text_accuracy': text_correct / max(total, 1),
            'visual_accuracy': visual_correct / max(total, 1),
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
