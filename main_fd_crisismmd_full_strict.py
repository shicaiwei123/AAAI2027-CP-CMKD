import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader

from dataset.CrisisMMDDataset import CrisisMMDDataset
from models.crisis_models import ImageClassifier, TextClassifier
from utils.utils import setup_seed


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
    parser.add_argument('--dataset', default='CRISISMMD', choices=['CRISISMMD'])
    parser.add_argument('--task', default='humanitarian', choices=['humanitarian'])
    parser.add_argument('--data_root', default='datasets/mmd/CrisisMMD_v2.0')
    parser.add_argument('--split_variant', default='agreed_label', choices=['agreed_label'])
    parser.add_argument('--split_root', default='datasets/mmd/CrisisMMD_v2.0/agreed_label')
    parser.add_argument('--bert_model_name', default='bert-base-uncased')
    parser.add_argument('--text_pooling', default='mean', choices=['mean'])
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--embed_dim', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--text_learning_rate', type=float, default=1e-5)
    parser.add_argument('--visual_learning_rate', type=float, default=1e-2)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--pretrained_visual', action='store_true')
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--max_train_batches', type=int, default=-1)
    parser.add_argument('--max_eval_batches', type=int, default=-1)
    parser.add_argument('--ckpt_path', default='ckpt')
    parser.add_argument('--logs_path', default='logs')
    parser.add_argument('--text_teacher_path', required=True)
    parser.add_argument('--visual_teacher_path', required=True)

    parser.add_argument('--align_weight', type=float, default=1.0)
    parser.add_argument('--logit_kd_weight', type=float, default=0.3)
    parser.add_argument('--logit_kd_T', type=float, default=4.0)
    parser.add_argument('--feature_consensus_weight', type=float, default=0.3)
    parser.add_argument('--feature_consensus_tau', type=float, default=0.2)
    parser.add_argument('--baseline_kl_weight_text', type=float, default=0.3)
    parser.add_argument('--baseline_kl_weight_visual', type=float, default=0.1)
    parser.add_argument('--baseline_kl_T', type=float, default=4.0)
    parser.add_argument('--disable_entropy_weight', action='store_true')
    parser.add_argument('--exp_tag', default='unified_full')
    parser.set_defaults(train=True)
    return parser.parse_args()


class PrototypeBank(nn.Module):
    def __init__(self, num_classes, embed_dim, momentum=0.9):
        super().__init__()
        self.momentum = momentum
        for name in ['text_student', 'visual_student', 'text_teacher', 'visual_teacher']:
            self.register_buffer(name, torch.zeros(num_classes, embed_dim))
            self.register_buffer(name + '_seen', torch.zeros(num_classes))

    @torch.no_grad()
    def update(self, name, features, labels):
        features = F.normalize(features.detach(), dim=1)
        bank = getattr(self, name)
        seen = getattr(self, name + '_seen')
        for class_id in labels.unique().tolist():
            class_id = int(class_id)
            class_feature = features[labels == class_id].mean(dim=0)
            if seen[class_id] == 0:
                bank[class_id] = class_feature
            else:
                bank[class_id] = F.normalize(
                    self.momentum * bank[class_id]
                    + (1.0 - self.momentum) * class_feature,
                    dim=0,
                )
            seen[class_id] += 1


def append_log(path, line):
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(line + '\n')
        handle.flush()


def load_model_checkpoint(model, path, device):
    if not os.path.exists(path):
        raise FileNotFoundError('Checkpoint not found: {}'.format(path))
    checkpoint = torch.load(path, map_location=device)
    if 'model' not in checkpoint:
        raise KeyError('Checkpoint has no `model` state: {}'.format(path))
    missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model'], strict=False)
    allowed_unexpected = {
        key for key in unexpected_keys if key.endswith('embeddings.position_ids')
    }
    unsupported_unexpected = set(unexpected_keys) - allowed_unexpected
    if missing_keys or unsupported_unexpected:
        raise RuntimeError(
            'Checkpoint state mismatch for {}: missing={}, unexpected={}'.format(
                path,
                missing_keys,
                sorted(unsupported_unexpected),
            )
        )
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def build_entropy_weight(student_logits, labels):
    probabilities = F.softmax(student_logits, dim=1)
    entropy = -(probabilities * probabilities.clamp_min(1e-10).log()).sum(dim=1)
    normalized_entropy = (entropy / np.log(student_logits.shape[1])).clamp(0.0, 1.0)
    correct = student_logits.argmax(dim=1).eq(labels)
    weight = torch.where(correct, normalized_entropy, torch.ones_like(normalized_entropy))
    return weight, normalized_entropy


def weighted_cross_entropy(logits, labels, sample_weight=None):
    loss = F.cross_entropy(logits, labels, reduction='none')
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def shared_consensus_target(student_logits, teacher_logits, temperature):
    with torch.no_grad():
        student_probability = F.softmax(student_logits.detach() / temperature, dim=1)
        teacher_probability = F.softmax(teacher_logits / temperature, dim=1)
        target = torch.sqrt((student_probability * teacher_probability).clamp_min(1e-8))
        return target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)


def weighted_probability_kd(student_logits, target_probability, temperature, sample_weight=None):
    loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        target_probability,
        reduction='none',
    ).sum(dim=1) * (temperature ** 2)
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def weighted_logit_kd(student_logits, teacher_logits, temperature, sample_weight=None):
    target_probability = F.softmax(teacher_logits / temperature, dim=1)
    return weighted_probability_kd(
        student_logits,
        target_probability,
        temperature,
        sample_weight,
    )


def prototype_logits(features, prototypes, temperature):
    normalized_features = F.normalize(features, dim=1)
    normalized_prototypes = F.normalize(prototypes, dim=1)
    return torch.matmul(normalized_features, normalized_prototypes.t()) / temperature


def feature_consensus_loss(
    student_features,
    teacher_features,
    student_prototypes,
    teacher_prototypes,
    temperature,
    sample_weight=None,
):
    student_logits = prototype_logits(student_features, student_prototypes, temperature)
    with torch.no_grad():
        detached_student_logits = prototype_logits(
            student_features.detach(),
            student_prototypes,
            temperature,
        )
        teacher_logits = prototype_logits(
            teacher_features,
            teacher_prototypes,
            temperature,
        )
        student_probability = F.softmax(detached_student_logits, dim=1)
        teacher_probability = F.softmax(teacher_logits, dim=1)
        target = torch.sqrt((student_probability * teacher_probability).clamp_min(1e-8))
        target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
    loss = F.kl_div(
        F.log_softmax(student_logits, dim=1),
        target,
        reduction='none',
    ).sum(dim=1)
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def build_dataloaders(args, tokenizer):
    train_dataset = CrisisMMDDataset(args, split='train', tokenizer=tokenizer)
    dev_dataset = CrisisMMDDataset(args, split='dev', tokenizer=tokenizer)
    test_dataset = CrisisMMDDataset(args, split='test', tokenizer=tokenizer)
    common = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'pin_memory': args.use_cuda,
    }
    return (
        train_dataset,
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(dev_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
    )


def move_batch(batch, device):
    input_ids, attention_mask, image, labels = batch
    return (
        input_ids.to(device),
        attention_mask.to(device),
        image.to(device),
        labels.to(device),
    )


def train_epoch(
    args,
    epoch,
    text_teacher,
    visual_teacher,
    text_student,
    visual_student,
    text_task_head,
    visual_task_head,
    text_align_head,
    visual_align_head,
    prototype_bank,
    dataloader,
    text_optimizer,
    other_optimizer,
    device,
):
    text_student.train()
    visual_student.train()
    text_task_head.train()
    visual_task_head.train()
    text_align_head.train()
    visual_align_head.train()

    progress = min(float(epoch) / max(args.epochs, 1), 1.0)
    text_lr = args.text_learning_rate * ((1.0 - progress) ** 0.9)
    visual_lr = args.visual_learning_rate * ((1.0 - progress) ** 0.9)
    for group in text_optimizer.param_groups:
        group['lr'] = text_lr
    for group in other_optimizer.param_groups:
        group['lr'] = visual_lr

    component_names = [
        'task_text',
        'task_visual',
        'align_text',
        'align_visual',
        'sc_text',
        'sc_visual',
        'baseline_text',
        'baseline_visual',
        'proto_text',
        'proto_visual',
        'total_text',
        'total_visual',
        'total',
        'entropy_text',
        'entropy_visual',
    ]
    component_sums = {name: 0.0 for name in component_names}
    batches = 0

    for batch_index, batch in enumerate(dataloader):
        if args.max_train_batches > 0 and batch_index >= args.max_train_batches:
            break
        input_ids, attention_mask, image, labels = move_batch(batch, device)

        with torch.no_grad():
            text_teacher_features, text_teacher_logits = text_teacher(input_ids, attention_mask)
            visual_teacher_features, visual_teacher_logits = visual_teacher(image)

        text_student_features, text_student_logits = text_student(input_ids, attention_mask)
        visual_student_features, visual_student_logits = visual_student(image)

        prototype_bank.update('text_student', text_student_features, labels)
        prototype_bank.update('visual_student', visual_student_features, labels)
        prototype_bank.update('text_teacher', text_teacher_features, labels)
        prototype_bank.update('visual_teacher', visual_teacher_features, labels)

        weight_text, entropy_text = build_entropy_weight(text_student_logits, labels)
        weight_visual, entropy_visual = build_entropy_weight(visual_student_logits, labels)
        if args.disable_entropy_weight:
            weight_text = None
            weight_visual = None

        loss_task_text = (
            F.cross_entropy(text_student_logits, labels)
            + F.cross_entropy(text_task_head(text_student_features), labels)
        )
        loss_task_visual = (
            F.cross_entropy(visual_student_logits, labels)
            + F.cross_entropy(visual_task_head(visual_student_features), labels)
        )

        loss_align_text = (
            weighted_cross_entropy(text_align_head(text_student_features), labels)
            + weighted_cross_entropy(text_align_head(visual_teacher_features), labels)
        )
        loss_align_visual = (
            weighted_cross_entropy(visual_align_head(visual_student_features), labels)
            + weighted_cross_entropy(visual_align_head(text_teacher_features), labels)
        )

        target_text = shared_consensus_target(
            text_student_logits,
            visual_teacher_logits,
            args.logit_kd_T,
        )
        target_visual = shared_consensus_target(
            visual_student_logits,
            text_teacher_logits,
            args.logit_kd_T,
        )
        loss_sc_text = weighted_probability_kd(
            text_student_logits,
            target_text,
            args.logit_kd_T,
            weight_text,
        )
        loss_sc_visual = weighted_probability_kd(
            visual_student_logits,
            target_visual,
            args.logit_kd_T,
            weight_visual,
        )

        loss_baseline_text = weighted_logit_kd(
            text_student_logits,
            text_teacher_logits,
            args.baseline_kl_T,
        )
        loss_baseline_visual = weighted_logit_kd(
            visual_student_logits,
            visual_teacher_logits,
            args.baseline_kl_T,
        )

        loss_proto_text = feature_consensus_loss(
            text_student_features,
            visual_teacher_features,
            prototype_bank.text_student,
            prototype_bank.visual_teacher,
            args.feature_consensus_tau,
            weight_text,
        )
        loss_proto_visual = feature_consensus_loss(
            visual_student_features,
            text_teacher_features,
            prototype_bank.visual_student,
            prototype_bank.text_teacher,
            args.feature_consensus_tau,
            weight_visual,
        )

        loss_text = (
            loss_task_text
            + args.align_weight * loss_align_text
            + args.logit_kd_weight * loss_sc_text
            + args.baseline_kl_weight_text * loss_baseline_text
            + args.feature_consensus_weight * loss_proto_text
        )
        loss_visual = (
            loss_task_visual
            + args.align_weight * loss_align_visual
            + args.logit_kd_weight * loss_sc_visual
            + args.baseline_kl_weight_visual * loss_baseline_visual
            + args.feature_consensus_weight * loss_proto_visual
        )
        loss = loss_text + loss_visual

        text_optimizer.zero_grad()
        other_optimizer.zero_grad()
        loss.backward()
        text_optimizer.step()
        other_optimizer.step()

        values = {
            'task_text': loss_task_text,
            'task_visual': loss_task_visual,
            'align_text': loss_align_text,
            'align_visual': loss_align_visual,
            'sc_text': loss_sc_text,
            'sc_visual': loss_sc_visual,
            'baseline_text': loss_baseline_text,
            'baseline_visual': loss_baseline_visual,
            'proto_text': loss_proto_text,
            'proto_visual': loss_proto_visual,
            'total_text': loss_text,
            'total_visual': loss_visual,
            'total': loss,
            'entropy_text': entropy_text.mean(),
            'entropy_visual': entropy_visual.mean(),
        }
        for name, value in values.items():
            component_sums[name] += value.item()
        batches += 1

    denominator = max(batches, 1)
    return {name: value / denominator for name, value in component_sums.items()}


def evaluate(args, text_model, visual_model, dataloader, device, label_names):
    text_model.eval()
    visual_model.eval()
    num_classes = len(label_names)
    text_correct = np.zeros(num_classes, dtype=np.int64)
    visual_correct = np.zeros(num_classes, dtype=np.int64)
    class_count = np.zeros(num_classes, dtype=np.int64)

    with torch.no_grad():
        for batch_index, batch in enumerate(dataloader):
            if args.max_eval_batches > 0 and batch_index >= args.max_eval_batches:
                break
            input_ids, attention_mask, image, labels = move_batch(batch, device)
            _, text_logits = text_model(input_ids, attention_mask)
            _, visual_logits = visual_model(image)
            text_prediction = text_logits.argmax(dim=1)
            visual_prediction = visual_logits.argmax(dim=1)
            for class_id in range(num_classes):
                mask = labels == class_id
                class_count[class_id] += mask.sum().item()
                text_correct[class_id] += (text_prediction[mask] == class_id).sum().item()
                visual_correct[class_id] += (visual_prediction[mask] == class_id).sum().item()

    total = max(class_count.sum(), 1)
    text_per_class = np.divide(
        text_correct,
        class_count,
        out=np.zeros_like(text_correct, dtype=np.float64),
        where=class_count > 0,
    )
    visual_per_class = np.divide(
        visual_correct,
        class_count,
        out=np.zeros_like(visual_correct, dtype=np.float64),
        where=class_count > 0,
    )
    return {
        'text_acc': float(text_correct.sum() / total),
        'visual_acc': float(visual_correct.sum() / total),
        'text_per_class': {
            name: float(text_per_class[index]) for index, name in enumerate(label_names)
        },
        'visual_per_class': {
            name: float(visual_per_class[index]) for index, name in enumerate(label_names)
        },
        'class_count': {
            name: int(class_count[index]) for index, name in enumerate(label_names)
        },
    }


def build_checkpoint(
    epoch,
    args,
    selected_by,
    dev_metrics,
    test_metrics,
    text_student,
    visual_student,
    heads,
    prototype_bank,
):
    return {
        'epoch': epoch,
        'selected_by': selected_by,
        'dev_metrics': dev_metrics,
        'test_metrics': test_metrics,
        'text_student': text_student.state_dict(),
        'visual_student': visual_student.state_dict(),
        'heads': heads.state_dict(),
        'prototype_bank': prototype_bank.state_dict(),
        'config': vars(args),
    }


def main():
    args = get_args()
    if not args.train:
        raise ValueError('Use --train to launch CrisisMMD Full training')
    if args.pretrained_visual:
        raise ValueError('Strict CrisisMMD runs require visual training from scratch.')
    if AutoTokenizer is None:
        raise ImportError('transformers is unavailable: {}'.format(TOKENIZER_IMPORT_ERROR))

    args.use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda:{}'.format(args.gpu) if args.use_cuda else 'cpu')
    setup_seed(args.random_seed)

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model_name)
    train_dataset, train_loader, dev_loader, test_loader = build_dataloaders(args, tokenizer)
    label_names = train_dataset.label_names
    num_classes = len(label_names)

    text_teacher = load_model_checkpoint(
        TextClassifier(args, num_classes),
        args.text_teacher_path,
        device,
    )
    visual_teacher = load_model_checkpoint(
        ImageClassifier(args, num_classes),
        args.visual_teacher_path,
        device,
    )
    text_student = TextClassifier(args, num_classes).to(device)
    visual_student = ImageClassifier(args, num_classes).to(device)

    heads = nn.ModuleDict({
        'text_task': nn.Linear(args.embed_dim, num_classes),
        'visual_task': nn.Linear(args.embed_dim, num_classes),
        'text_align': nn.Linear(args.embed_dim, num_classes),
        'visual_align': nn.Linear(args.embed_dim, num_classes),
    }).to(device)
    prototype_bank = PrototypeBank(num_classes, args.embed_dim).to(device)

    text_optimizer = Adam(text_student.parameters(), lr=args.text_learning_rate)
    other_optimizer = SGD(
        list(visual_student.parameters()) + list(heads.parameters()),
        lr=args.visual_learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = (
        'model-CRISISMMD-humanitarian-full-ta-sc-p-b-'
        'bsz{}-ep{}-{}-{}'.format(args.batch_size, args.epochs, args.exp_tag, timestamp)
    )
    save_dir = os.path.join(args.ckpt_path, 'FD_CrisisMMD_full', run_name)
    log_dir = os.path.join(args.logs_path, 'FD_CrisisMMD_full')
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'train_loss-{}.txt'.format(run_name))
    append_log(log_path, '# config {}'.format(json.dumps(vars(args), sort_keys=True)))

    best_text = {'epoch': -1, 'dev_acc': -1.0, 'test_metrics': None}
    best_visual = {'epoch': -1, 'dev_acc': -1.0, 'test_metrics': None}

    for epoch in range(args.epochs):
        start = time.time()
        components = train_epoch(
            args,
            epoch,
            text_teacher,
            visual_teacher,
            text_student,
            visual_student,
            heads['text_task'],
            heads['visual_task'],
            heads['text_align'],
            heads['visual_align'],
            prototype_bank,
            train_loader,
            text_optimizer,
            other_optimizer,
            device,
        )
        dev_metrics = evaluate(
            args,
            text_student,
            visual_student,
            dev_loader,
            device,
            label_names,
        )
        epoch_record = {
            'epoch': epoch,
            'seconds': time.time() - start,
            'components': components,
            'dev': dev_metrics,
        }
        append_log(log_path, json.dumps(epoch_record, sort_keys=True))
        print(json.dumps({
            'epoch': epoch,
            'loss': components['total'],
            'dev_text': dev_metrics['text_acc'],
            'dev_visual': dev_metrics['visual_acc'],
            'seconds': epoch_record['seconds'],
        }, sort_keys=True), flush=True)

        if dev_metrics['text_acc'] > best_text['dev_acc']:
            best_text = {
                'epoch': epoch,
                'dev_acc': dev_metrics['text_acc'],
                'test_metrics': None,
            }
            torch.save(
                build_checkpoint(
                    epoch,
                    args,
                    'text',
                    dev_metrics,
                    None,
                    text_student,
                    visual_student,
                    heads,
                    prototype_bank,
                ),
                os.path.join(save_dir, 'best_text.pt'),
            )

        if dev_metrics['visual_acc'] > best_visual['dev_acc']:
            best_visual = {
                'epoch': epoch,
                'dev_acc': dev_metrics['visual_acc'],
                'test_metrics': None,
            }
            torch.save(
                build_checkpoint(
                    epoch,
                    args,
                    'visual',
                    dev_metrics,
                    None,
                    text_student,
                    visual_student,
                    heads,
                    prototype_bank,
                ),
                os.path.join(save_dir, 'best_visual.pt'),
            )

    def test_selected_checkpoint(filename):
        checkpoint_path = os.path.join(save_dir, filename)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        text_student.load_state_dict(checkpoint['text_student'])
        visual_student.load_state_dict(checkpoint['visual_student'])
        test_metrics = evaluate(
            args,
            text_student,
            visual_student,
            test_loader,
            device,
            label_names,
        )
        checkpoint['test_metrics'] = test_metrics
        torch.save(checkpoint, checkpoint_path)
        return test_metrics

    best_text['test_metrics'] = test_selected_checkpoint('best_text.pt')
    best_visual['test_metrics'] = test_selected_checkpoint('best_visual.pt')

    summary = {
        'run_name': run_name,
        'save_dir': save_dir,
        'log_path': log_path,
        'best_text': best_text,
        'best_visual': best_visual,
        'label_names': label_names,
    }
    with open(os.path.join(save_dir, 'summary.json'), 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
