import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader

from dataset.CrisisMMDDataset import CrisisMMDDataset
from models.crisis_models import TextClassifier, ImageClassifier

try:
    from utils.utils import setup_seed
except Exception:  # pragma: no cover
    from remote_utils_utils import setup_seed

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

try:
    from transformers import AutoTokenizer
except Exception as exc:  # pragma: no cover
    AutoTokenizer = None
    TOKENIZER_IMPORT_ERROR = exc
else:
    TOKENIZER_IMPORT_ERROR = None


def poly_adjust(base_lr, epoch, max_epoch, optimizer, power=0.9):
    current_lr = base_lr * ((1 - float(epoch) / max(max_epoch, 1)) ** power)
    for group in optimizer.param_groups:
        group['lr'] = current_lr
    return current_lr


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='CRISISMMD', choices=['CRISISMMD'])
    parser.add_argument('--task', default='humanitarian', choices=['humanitarian', 'informative'])
    parser.add_argument('--modality', required=True, choices=['text', 'visual'])
    parser.add_argument('--data_root', default='datasets/mmd/CrisisMMD_v2.0')
    parser.add_argument('--split_variant', default='agreed_label', choices=['all', 'agreed_label'])
    parser.add_argument('--split_root', default=None)
    parser.add_argument('--bert_model_name', default='bert-base-uncased')
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--text_pooling', default='mean', choices=['mean', 'last_token'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--embed_dim', type=int, default=512)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--text_learning_rate', type=float, default=1e-5)
    parser.add_argument('--visual_learning_rate', type=float, default=1e-2)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--text_dropout', type=float, default=0.0)
    parser.add_argument('--visual_dropout', type=float, default=None)
    parser.add_argument('--pretrained_visual', action='store_true')
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--ckpt_path', default='ckpt')
    parser.add_argument('--logs_path', default='logs')
    parser.set_defaults(train=True)
    args = parser.parse_args()
    if args.gpu is None:
        args.gpu = 1 if args.modality == 'visual' else 0
    apply_crisismmd_defaults(args)
    return args


def apply_crisismmd_defaults(args):
    if args.modality == 'text':
        if args.epochs is None:
            args.epochs = 20
        if args.weight_decay is None:
            args.weight_decay = 5e-4
        if args.visual_dropout is None:
            args.visual_dropout = 0.0
        return

    # CrisisMMD visual teacher follows CREMAD-style visual optimization:
    # keep the SGD regime, remove dropout, and train longer. Only the network
    # backbone changes from the ResNet-style setup to MobileNetV2.
    if args.epochs is None:
        args.epochs = 100
    if args.weight_decay is None:
        args.weight_decay = 0.0
    if args.visual_dropout is None:
        args.visual_dropout = 0.0


def build_tokenizer(args):
    if AutoTokenizer is None:
        raise ImportError(
            'transformers tokenizer is unavailable: {}'.format(TOKENIZER_IMPORT_ERROR)
        )
    return AutoTokenizer.from_pretrained(args.bert_model_name)


def build_model(args, num_classes):
    if args.modality == 'text':
        return TextClassifier(args, num_classes)
    return ImageClassifier(args, num_classes)


def build_optimizer(args, model):
    if args.modality == 'text':
        return Adam(model.parameters(), lr=args.text_learning_rate)
    return SGD(
        model.parameters(),
        lr=args.visual_learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


def forward_batch(args, model, batch, device):
    input_ids, attention_mask, image, label = batch
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    image = image.to(device)
    label = label.to(device)
    if args.modality == 'text':
        _, logits = model(input_ids, attention_mask)
    else:
        _, logits = model(image)
    return logits, label


def evaluate(args, model, dataloader, device):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for batch in dataloader:
            logits, label = forward_batch(args, model, batch, device)
            pred = torch.argmax(logits, dim=1)
            total += label.numel()
            correct += (pred == label).sum().item()
    return correct / max(total, 1)


def train_one_epoch(args, model, dataloader, optimizer, device):
    criterion = nn.CrossEntropyLoss()
    model.train()
    running_loss = 0.0
    for batch in dataloader:
        logits, label = forward_batch(args, model, batch, device)
        loss = criterion(logits, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / max(len(dataloader), 1)


def auto_lr(args):
    return args.text_learning_rate if args.modality == 'text' else args.visual_learning_rate


def main():
    args = get_args()
    if args.pretrained_visual:
        raise ValueError('Strict CrisisMMD runs require visual training from scratch.')
    args.use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda:{}'.format(args.gpu) if args.use_cuda else 'cpu')
    setup_seed(args.random_seed)

    tokenizer = build_tokenizer(args)
    train_dataset = CrisisMMDDataset(args, split='train', tokenizer=tokenizer)
    dev_dataset = CrisisMMDDataset(args, split='dev', tokenizer=tokenizer)
    test_dataset = CrisisMMDDataset(args, split='test', tokenizer=tokenizer)
    num_classes = len(train_dataset.label_names)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.use_cuda,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.use_cuda,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.use_cuda,
    )

    model = build_model(args, num_classes).to(device)
    optimizer = build_optimizer(args, model)

    if not args.train:
        raise ValueError('Use --train for CrisisMMD unimodal training')

    time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    modality_tag = args.modality
    if args.modality == 'text':
        modality_tag = '{}-{}'.format(args.modality, args.text_pooling)
    run_name = 'model-{}-{}-{}-bsz{}-ep{}-{}'.format(
        args.dataset,
        args.task,
        modality_tag,
        args.batch_size,
        args.epochs,
        time_str,
    )
    save_dir = os.path.join(args.ckpt_path, 'unimodality-{}'.format(args.modality), run_name)
    log_dir = os.path.join(args.logs_path, 'unimodality-{}'.format(args.modality))
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'train_loss-{}.txt'.format(run_name))

    with open(os.path.join(save_dir, 'label_mapping.json'), 'w', encoding='utf-8') as f:
        json.dump({'label_names': train_dataset.label_names}, f, ensure_ascii=False, indent=2)

    best_dev = -1.0
    best_epoch = -1
    best_test = None
    base_lr = auto_lr(args)

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('# config {}\n'.format(json.dumps(vars(args), ensure_ascii=False, sort_keys=True)))
        for epoch in range(args.epochs):
            lr = poly_adjust(base_lr, epoch, args.epochs, optimizer)
            train_loss = train_one_epoch(args, model, train_loader, optimizer, device)
            dev_acc = evaluate(args, model, dev_loader, device)
            f.write('{}\t{}\t{}\t{}\n'.format(epoch, lr, train_loss, dev_acc))
            f.flush()

            if dev_acc > best_dev:
                best_dev = dev_acc
                best_epoch = epoch
                torch.save(
                    {
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_dev_acc': best_dev,
                        'best_test_acc': None,
                        'best_epoch': best_epoch,
                        'label_names': train_dataset.label_names,
                        'config': vars(args),
                    },
                    os.path.join(save_dir, 'best.pt'),
                )

    best_path = os.path.join(save_dir, 'best.pt')
    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint['model'])
    best_test = evaluate(args, model, test_loader, device)
    best_checkpoint['best_test_acc'] = best_test
    torch.save(best_checkpoint, best_path)

    summary = {
        'best_epoch': best_epoch,
        'best_dev_acc': best_dev,
        'best_test_acc': best_test,
        'save_dir': save_dir,
        'log_path': log_path,
    }
    with open(os.path.join(save_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
