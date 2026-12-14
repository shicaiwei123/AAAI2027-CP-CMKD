import argparse
import json
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset.AVEDataset import AVEDataset
from main_fd_repdistill_alignstudy import (
    FDFilter,
    AClassifier,
    VClassifier,
    build_task_heads,
    build_shared_align_heads,
    FrozenTeacherHeadAlign,
    evaluate_predictions,
)


def load_class_names(data_root):
    test_txt = os.path.join(data_root, 'testSet.txt')
    classes = []
    with open(test_txt, 'r', encoding='utf-8') as f:
        for line in f:
            name = line.split('&')[0]
            if name not in classes:
                classes.append(name)
    return classes


def build_args_from_config(config):
    args = SimpleNamespace(**config)
    args.use_cuda = torch.cuda.is_available() and not getattr(args, 'no_cuda', False)
    return args


def load_modules(args, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_cfg = ckpt['config']
    ckpt_args = build_args_from_config(ckpt_cfg)

    a_s_model = AClassifier(ckpt_args).to(device)
    v_s_model = VClassifier(ckpt_args).to(device)
    a_s_model.load_state_dict(ckpt['audio_student'])
    v_s_model.load_state_dict(ckpt['visual_student'])

    fd_filters = nn.ModuleDict({'audio': FDFilter(), 'visual': FDFilter()}).to(device)
    fd_filters['audio'].load_state_dict(ckpt['fd_filter']['audio'])
    fd_filters['visual'].load_state_dict(ckpt['fd_filter']['visual'])

    task_heads = build_task_heads(28).to(device)
    task_heads.load_state_dict(ckpt['heads'])

    if ckpt_cfg['align_variant'] in ['shared_head', 'shared_head_base']:
        align_module = build_shared_align_heads(28).to(device)
    else:
        audio_teacher_path = ckpt_cfg['audio_teacher_path']
        visual_teacher_path = ckpt_cfg['visual_teacher_path']
        a_t_model = AClassifier(ckpt_args).to(device)
        v_t_model = VClassifier(ckpt_args).to(device)
        a_t_model.load_state_dict(torch.load(audio_teacher_path, map_location=device)['model'])
        v_t_model.load_state_dict(torch.load(visual_teacher_path, map_location=device)['model'])
        align_module = FrozenTeacherHeadAlign(a_t_model, v_t_model).to(device)
    if ckpt.get('align_state'):
        align_module.load_state_dict(ckpt['align_state'])

    return ckpt_args, ckpt, a_s_model, v_s_model, fd_filters, task_heads, align_module


def evaluate_checkpoint(args, checkpoint_path):
    device = torch.device('cuda:0' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    ckpt_args, ckpt, a_s_model, v_s_model, fd_filters, task_heads, _ = load_modules(args, checkpoint_path, device)

    eval_args = SimpleNamespace(**dict(vars(ckpt_args)))
    eval_args.num_workers = args.num_workers
    eval_args.num_frame = args.num_frame
    eval_args.fps = getattr(ckpt_args, 'fps', 1)
    eval_args.data_root = args.data_root or ckpt_args.data_root

    dataset = AVEDataset(eval_args, mode='test')
    label_names = load_class_names(eval_args.data_root)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=False,
    )

    softmax = nn.Softmax(dim=1)
    n_classes = len(label_names)

    a_s_model.eval()
    v_s_model.eval()
    fd_filters.eval()
    task_heads.eval()

    metrics = {
        'audio_main': {'num': [0.0 for _ in range(n_classes)], 'acc': [0.0 for _ in range(n_classes)]},
        'visual_main': {'num': [0.0 for _ in range(n_classes)], 'acc': [0.0 for _ in range(n_classes)]},
        'audio_low': {'num': [0.0 for _ in range(n_classes)], 'acc': [0.0 for _ in range(n_classes)]},
        'audio_high': {'num': [0.0 for _ in range(n_classes)], 'acc': [0.0 for _ in range(n_classes)]},
        'visual_low': {'num': [0.0 for _ in range(n_classes)], 'acc': [0.0 for _ in range(n_classes)]},
        'visual_high': {'num': [0.0 for _ in range(n_classes)], 'acc': [0.0 for _ in range(n_classes)]},
    }

    with torch.no_grad():
        for spec, image, label in dataloader:
            spec = spec.to(device)
            image = image.to(device)
            label = label.to(device)
            batch_size = label.shape[0]

            audio_student = a_s_model.distill_bundle(spec.unsqueeze(1).float())
            visual_student = v_s_model.distill_bundle(image.float(), batch_size)

            if getattr(ckpt_args, 'align_variant', 'shared_head') == 'shared_head_base':
                out_a_low = task_heads['cls_task_a_base'](audio_student['feat_vec'])
                out_a_high = out_a_low
                out_v_low = task_heads['cls_task_v_base'](visual_student['feat_vec'])
                out_v_high = out_v_low
            else:
                a_low, a_high = fd_filters['audio'](audio_student['feat_vec'])
                v_low, v_high = fd_filters['visual'](visual_student['feat_vec'])

                out_a_low = task_heads['cls_task_a_low'](a_low)
                out_a_high = task_heads['cls_task_a_high'](a_high)
                out_v_low = task_heads['cls_task_v_low'](v_low)
                out_v_high = task_heads['cls_task_v_high'](v_high)

            evaluate_predictions(softmax(audio_student['logits']), label, metrics['audio_main'])
            evaluate_predictions(softmax(visual_student['logits']), label, metrics['visual_main'])
            evaluate_predictions(softmax(out_a_low), label, metrics['audio_low'])
            evaluate_predictions(softmax(out_a_high), label, metrics['audio_high'])
            evaluate_predictions(softmax(out_v_low), label, metrics['visual_low'])
            evaluate_predictions(softmax(out_v_high), label, metrics['visual_high'])

    def summarize(name):
        correct = sum(metrics[name]['acc'])
        total = sum(metrics[name]['num'])
        return correct / total if total > 0 else 0.0

    def per_class(name):
        out = []
        for idx, label_name in enumerate(label_names):
            total = metrics[name]['num'][idx]
            correct = metrics[name]['acc'][idx]
            acc = correct / total if total > 0 else 0.0
            out.append({
                'class_index': idx,
                'label': label_name,
                'correct': int(correct),
                'total': int(total),
                'accuracy': acc,
            })
        return out

    return {
        'checkpoint_path': checkpoint_path,
        'selected_by': ckpt.get('selected_by'),
        'tracked_metrics': ckpt.get('tracked_metrics', {}),
        'overall': {
            'acc_a_main': summarize('audio_main'),
            'acc_v_main': summarize('visual_main'),
            'acc_a_low': summarize('audio_low'),
            'acc_a_high': summarize('audio_high'),
            'acc_v_low': summarize('visual_low'),
            'acc_v_high': summarize('visual_high'),
        },
        'per_class': {
            'audio_main': per_class('audio_main'),
            'visual_main': per_class('visual_main'),
            'audio_low': per_class('audio_low'),
            'audio_high': per_class('audio_high'),
            'visual_low': per_class('visual_low'),
            'visual_high': per_class('visual_high'),
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', required=True)
    parser.add_argument('--output_json', required=True)
    parser.add_argument('--data_root', default='datasets/ave/AVE_Dataset')
    parser.add_argument('--num_frame', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--no_cuda', action='store_true')
    args = parser.parse_args()

    best_audio_path = os.path.join(args.exp_dir, 'best_audio.pt')
    best_visual_path = os.path.join(args.exp_dir, 'best_visual.pt')

    result_audio = evaluate_checkpoint(args, best_audio_path)
    result_visual = evaluate_checkpoint(args, best_visual_path)

    summary = {
        'exp_dir': args.exp_dir,
        'audio_from_best_audio': {
            'overall': result_audio['overall']['acc_a_main'],
            'per_class': result_audio['per_class']['audio_main'],
            'selected_by': result_audio['selected_by'],
            'tracked_metrics': result_audio['tracked_metrics'],
        },
        'visual_from_best_visual': {
            'overall': result_visual['overall']['acc_v_main'],
            'per_class': result_visual['per_class']['visual_main'],
            'selected_by': result_visual['selected_by'],
            'tracked_metrics': result_visual['tracked_metrics'],
        },
        'aux_from_best_audio': result_audio['overall'],
        'aux_from_best_visual': result_visual['overall'],
    }

    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
