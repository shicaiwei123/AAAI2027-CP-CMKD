import argparse
import copy
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tqdm
from torch.utils.data import DataLoader

try:
    from dataset.AVEDataset import AVEDataset
except ImportError:
    AVEDataset = None
try:
    from dataset.CremadDataset import CremadDataset
except ImportError:
    CremadDataset = None
try:
    from dataset.KSDataset import KSDataset
except ImportError:
    KSDataset = None
from models.basic_model import AClassifier, VClassifier
from utils.utils import FDFilter, Classifier, adjust_lr, setup_seed, weight_init
from RepDistiller.distiller_zoo import DistillKL, Similarity


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='AVE', choices=['AVE', 'CREMAD', 'KINECTSOUND'])
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--embed_dim', default=512, type=int)
    parser.add_argument('--fps', default=1, type=int)
    parser.add_argument('--num_frame', default=None, type=int)
    parser.add_argument('--optimizer', default='SGD', type=str)
    parser.add_argument('--learning_rate', default=0.01, type=float)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--data_root', default='datasets/ave/AVE_Dataset', type=str)
    parser.add_argument('--ckpt_path', default='ckpt', type=str)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--logs_path', default='logs', type=str)
    parser.add_argument('--random_seed', default=0, type=int)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--max_train_batches', default=-1, type=int)
    parser.add_argument('--max_eval_batches', default=-1, type=int)
    parser.add_argument('--audio_teacher_path', type=str, default=None)
    parser.add_argument('--visual_teacher_path', type=str, default=None)
    parser.add_argument('--audio_student_init_path', type=str, default=None)
    parser.add_argument('--visual_student_init_path', type=str, default=None)
    parser.add_argument('--audio_path', type=str, default=None)
    parser.add_argument('--visual_path', type=str, default=None)
    parser.add_argument('--student_init', default='random', choices=['random', 'baseline'])

    parser.add_argument('--feature_kd', default='sp', choices=['sp'])
    parser.add_argument('--feature_source', default='base', choices=['base'])
    parser.add_argument('--feature_kd_weight', type=float, default=0.0)
    parser.add_argument('--entropy_kd', action='store_true')
    parser.add_argument('--disable_entropy_kd', dest='entropy_kd', action='store_false')
    parser.add_argument('--logit_kd_variant', default='shared_consensus',
                        choices=['none', 'blended_teacher', 'dkd', 'shared_consensus', 'raw_teacher'])
    parser.add_argument('--blend_alpha', default=0.7, type=float)
    parser.add_argument('--logit_kd_weight', default=0.3, type=float)
    parser.add_argument('--logit_kd_weight_a', type=float, help='Audio SC weight; defaults to --logit_kd_weight')
    parser.add_argument('--logit_kd_weight_v', type=float, help='Visual SC weight; defaults to --logit_kd_weight')
    parser.add_argument('--logit_kd_T', default=4.0, type=float)
    parser.add_argument('--dkd_alpha', default=1.0, type=float)
    parser.add_argument('--dkd_beta', default=4.0, type=float)
    parser.add_argument('--shared_target_variant', default='geom_mean', choices=['geom_mean'])
    parser.add_argument('--shared_target_detach_student', action='store_true')
    parser.add_argument('--shared_target_eps', default=1e-8, type=float)
    parser.add_argument('--logit_entropy_kd', action='store_true')
    parser.add_argument('--logit_entropy_scope', default='both',
                        choices=['audio_only', 'visual_only', 'both'])
    parser.add_argument('--krc_gate_logit', action='store_true')
    parser.add_argument('--baseline_kl', action='store_true')
    parser.add_argument('--baseline_kl_weight', default=1.0, type=float)
    parser.add_argument('--baseline_kl_weight_a', default=0.3, type=float)
    parser.add_argument('--baseline_kl_weight_v', default=0.1, type=float)
    parser.add_argument('--baseline_kl_T', default=4.0, type=float)
    parser.add_argument('--audio_baseline_ref_path', type=str, default=None)
    parser.add_argument('--visual_baseline_ref_path', type=str, default=None)
    parser.add_argument('--baseline_kl_entropy_kd', action='store_true')
    parser.add_argument('--baseline_kl_entropy_scope', default='both',
                        choices=['audio_only', 'visual_only', 'both'])
    parser.add_argument('--feature_consensus', action='store_true')
    parser.add_argument('--feature_consensus_variant', default='shared_consensus',
                        choices=['shared_consensus', 'raw_teacher'])
    parser.add_argument('--feature_consensus_weight', default=0.3, type=float)
    parser.add_argument('--feature_consensus_weight_a', type=float, help='Audio P weight; defaults to --feature_consensus_weight')
    parser.add_argument('--feature_consensus_weight_v', type=float, help='Visual P weight; defaults to --feature_consensus_weight')
    parser.add_argument('--feature_consensus_tau', default=0.2, type=float)
    parser.add_argument('--prototype_momentum', default=0.9, type=float)
    parser.add_argument('--feature_consensus_entropy_kd', action='store_true')
    parser.add_argument('--feature_consensus_scope', default='both',
                        choices=['audio_only', 'visual_only', 'both'])
    parser.add_argument('--krc_gate_proto', action='store_true')
    parser.add_argument('--krc_threshold', default=0.0, type=float)
    parser.add_argument('--sc_proto_warmup_epochs', default=0, type=int)
    parser.add_argument('--sc_proto_entropy_warmup_epochs', default=0, type=int)

    parser.add_argument('--align_variant', default='shared_head_base',
                        choices=['shared_head', 'shared_head_base', 'frozen_teacher_head'])
    parser.add_argument('--align_weight', default=1.0, type=float)
    parser.add_argument('--align_source_scope', default='both',
                        choices=[
                            'both',
                            'teacher_only',
                            'student_only',
                            'audio_student_visual_teacher',
                            'audio_teacher_visual_student',
                            'audio_none_visual_teacher',
                        ])
    parser.add_argument('--align_entropy_kd', action='store_true')
    parser.add_argument('--align_entropy_scope', default='teacher_only',
                        choices=['teacher_only', 'student_only', 'all'])
    parser.add_argument('--exp_tag', default=None, type=str)

    parser.set_defaults(train=True, entropy_kd=False, logit_entropy_kd=True,
                        baseline_kl=True, feature_consensus=True,
                        feature_consensus_entropy_kd=True)
    parser.set_defaults(shared_target_detach_student=True)
    args = parser.parse_args()
    # Resolve overrides before logging and saving the checkpoint configuration.
    if args.logit_kd_weight_a is None:
        args.logit_kd_weight_a = args.logit_kd_weight
    if args.logit_kd_weight_v is None:
        args.logit_kd_weight_v = args.logit_kd_weight
    if args.feature_consensus_weight_a is None:
        args.feature_consensus_weight_a = args.feature_consensus_weight
    if args.feature_consensus_weight_v is None:
        args.feature_consensus_weight_v = args.feature_consensus_weight
    if args.num_frame is None:
        args.num_frame = 1 if args.dataset == 'CREMAD' else 3
    if args.exp_tag is None:
        args.exp_tag = {
            'CREMAD': 'repro_cremad_unified_full',
            'AVE': 'repro_ave_unified_full',
            'KINECTSOUND': 'ks_unified_full',
        }[args.dataset]
    return args


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def append_log(log_file, text):
    with open(log_file, 'a', encoding='utf-8') as handle:
        handle.write(text + '\n')
        handle.flush()


def auto_detect_teacher_paths(args):
    if args.audio_teacher_path is None:
        if args.dataset == 'CREMAD':
            args.audio_teacher_path = (
                './ckpt/unimodality-audio/model-CREMAD-frm1-bsz64-lr0.01/best.pt'
            )
        elif args.dataset == 'AVE':
            args.audio_teacher_path = (
                './ckpt/unimodality-audio/model-AVE-frm1-bsz64-lr0.01-20260522_143626/best.pt'
            )
        else:
            raise ValueError('--audio_teacher_path is required for KINECTSOUND')
    if args.visual_teacher_path is None:
        if args.dataset == 'CREMAD':
            args.visual_teacher_path = (
                './ckpt/unimodality-visual/model-CREMAD-frm1-bsz64-lr0.01-20260521_225801/best.pt'
            )
        elif args.dataset == 'AVE':
            args.visual_teacher_path = (
                './ckpt/unimodality-visual/model-AVE-frm3-bsz64-lr0.01-20260522_164117/best.pt'
            )
        else:
            raise ValueError('--visual_teacher_path is required for KINECTSOUND')
    if args.dataset == 'CREMAD':
        if args.audio_path is None:
            args.audio_path = 'datasets/cremad/CREMA-D/Audio-299'
        if args.visual_path is None:
            args.visual_path = 'datasets/cremad/CREMA-D'
    if not os.path.exists(args.audio_teacher_path):
        raise FileNotFoundError('Audio teacher checkpoint not found: {}'.format(args.audio_teacher_path))
    if not os.path.exists(args.visual_teacher_path):
        raise FileNotFoundError('Visual teacher checkpoint not found: {}'.format(args.visual_teacher_path))
    if args.audio_baseline_ref_path is None:
        args.audio_baseline_ref_path = args.audio_teacher_path
    if args.visual_baseline_ref_path is None:
        args.visual_baseline_ref_path = args.visual_teacher_path
    if args.audio_student_init_path is None:
        args.audio_student_init_path = args.audio_teacher_path
    if args.visual_student_init_path is None:
        args.visual_student_init_path = args.visual_teacher_path


def initialize_students(args, a_s_model, v_s_model, device):
    if args.student_init == 'random':
        a_s_model.apply(weight_init)
        v_s_model.apply(weight_init)
        return

    if not os.path.exists(args.audio_student_init_path):
        raise FileNotFoundError('Audio student init checkpoint not found: {}'.format(args.audio_student_init_path))
    if not os.path.exists(args.visual_student_init_path):
        raise FileNotFoundError('Visual student init checkpoint not found: {}'.format(args.visual_student_init_path))

    audio_ckpt = torch.load(args.audio_student_init_path, map_location=device)
    visual_ckpt = torch.load(args.visual_student_init_path, map_location=device)

    if 'model' not in audio_ckpt or 'model' not in visual_ckpt:
        raise KeyError('Baseline init expects unimodal checkpoints with a `model` key.')

    a_s_model.load_state_dict(audio_ckpt['model'])
    v_s_model.load_state_dict(visual_ckpt['model'])


def build_datasets(args):
    if args.dataset == 'AVE':
        if AVEDataset is None:
            raise ImportError('dataset.AVEDataset is required for AVE support')
        return AVEDataset(args, mode='train'), AVEDataset(args, mode='test')
    if args.dataset == 'CREMAD':
        if CremadDataset is None:
            raise ImportError('dataset.CremadDataset is required for CREMAD support')
        return CremadDataset(args, mode='train'), CremadDataset(args, mode='test')
    if args.dataset == 'KINECTSOUND':
        if KSDataset is None:
            raise ImportError('dataset.KSDataset is required for KINECTSOUND support')
        return (
            KSDataset(args, mode='train', data_path=args.data_root),
            KSDataset(args, mode='test', data_path=args.data_root),
        )
    raise NotImplementedError('Unsupported dataset {}'.format(args.dataset))


def get_num_classes(dataset):
    if dataset == 'AVE':
        return 28
    if dataset == 'CREMAD':
        return 6
    if dataset == 'KINECTSOUND':
        return 33
    raise NotImplementedError('Unsupported dataset {}'.format(dataset))


def build_task_heads(num_classes):
    return nn.ModuleDict({
        'cls_task_a_low': Classifier(512, num_classes),
        'cls_task_v_low': Classifier(512, num_classes),
        'cls_task_a_high': Classifier(512, num_classes),
        'cls_task_v_high': Classifier(512, num_classes),
        'cls_task_a_base': Classifier(512, num_classes),
        'cls_task_v_base': Classifier(512, num_classes),
    })


def build_shared_align_heads(num_classes):
    return nn.ModuleDict({
        'cls_align_a_low': Classifier(512, num_classes),
        'cls_align_a_high': Classifier(512, num_classes),
        'cls_align_v_low': Classifier(512, num_classes),
        'cls_align_v_high': Classifier(512, num_classes),
        'cls_align_a_base': Classifier(512, num_classes),
        'cls_align_v_base': Classifier(512, num_classes),
    })


class FrozenTeacherHeadAlign(nn.Module):
    def __init__(self, audio_teacher, visual_teacher):
        super().__init__()
        audio_dim = audio_teacher.classifier.in_features
        visual_dim = visual_teacher.classifier.in_features

        self.audio_to_visual_proj = nn.Identity() if audio_dim == visual_dim else nn.Linear(audio_dim, visual_dim)
        self.visual_to_audio_proj = nn.Identity() if visual_dim == audio_dim else nn.Linear(visual_dim, audio_dim)

        self.visual_teacher_classifier = copy.deepcopy(visual_teacher.classifier)
        self.audio_teacher_classifier = copy.deepcopy(audio_teacher.classifier)

        self.visual_teacher_classifier.eval()
        self.audio_teacher_classifier.eval()
        for param in self.visual_teacher_classifier.parameters():
            param.requires_grad = False
        for param in self.audio_teacher_classifier.parameters():
            param.requires_grad = False

    def forward_audio(self, audio_student_cls_feat):
        return self.visual_teacher_classifier(self.audio_to_visual_proj(audio_student_cls_feat))

    def forward_visual(self, visual_student_cls_feat):
        return self.audio_teacher_classifier(self.visual_to_audio_proj(visual_student_cls_feat))


class PrototypeBank(nn.Module):
    def __init__(self, num_classes, embed_dim, momentum=0.9):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.momentum = momentum
        for name in ['audio_student', 'visual_student', 'audio_teacher', 'visual_teacher']:
            self.register_buffer(name, torch.zeros(num_classes, embed_dim))
            self.register_buffer(name + '_seen', torch.zeros(num_classes))

    @torch.no_grad()
    def update_bank(self, bank_name, feat, label):
        feat = F.normalize(feat.detach(), dim=1)
        bank = getattr(self, bank_name)
        seen = getattr(self, bank_name + '_seen')
        for cls in label.unique().tolist():
            cls = int(cls)
            mask = label == cls
            cls_feat = feat[mask].mean(dim=0)
            if seen[cls] == 0:
                bank[cls] = cls_feat
            else:
                bank[cls] = F.normalize(
                    self.momentum * bank[cls] + (1.0 - self.momentum) * cls_feat,
                    dim=0,
                )
            seen[cls] += 1

    def get_bank(self, bank_name):
        return getattr(self, bank_name)


def build_optimizer(args, modules):
    params = []
    for module in modules:
        params.extend([param for param in module.parameters() if param.requires_grad])
    if args.optimizer == 'SGD':
        return optim.SGD(params, lr=args.learning_rate, momentum=0.9, weight_decay=5e-4)
    if args.optimizer == 'Adam':
        return optim.Adam(params, lr=args.learning_rate, betas=(0.9, 0.99))
    raise ValueError('Unsupported optimizer {}'.format(args.optimizer))


def load_reference_model(path, model, device):
    if not os.path.exists(path):
        raise FileNotFoundError('Reference checkpoint not found: {}'.format(path))
    ckpt = torch.load(path, map_location=device)
    if 'model' not in ckpt:
        raise KeyError('Reference checkpoint must contain a `model` key: {}'.format(path))
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def build_entropy_weight(student_logits, label, num_classes):
    prob = F.softmax(student_logits, dim=1)
    entropy = -torch.sum(prob * torch.log(prob.clamp_min(1e-10)), dim=1)
    norm_entropy = (entropy / np.log(num_classes)).clamp(0.0, 1.0)
    pred = student_logits.argmax(dim=1)
    correct = pred.eq(label)
    return torch.where(correct, norm_entropy, torch.ones_like(norm_entropy)), norm_entropy


def weighted_cross_entropy(logits, label, sample_weight=None):
    loss = F.cross_entropy(logits, label, reduction='none')
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def weighted_sp_loss(student_feat, teacher_feat, sample_weight=None):
    batch_size = student_feat.shape[0]
    student_feat = student_feat.view(batch_size, -1)
    teacher_feat = teacher_feat.view(batch_size, -1)

    gram_student = F.normalize(torch.mm(student_feat, student_feat.t()))
    gram_teacher = F.normalize(torch.mm(teacher_feat, teacher_feat.t()))
    diff_sq = (gram_teacher - gram_student).pow(2)

    row_loss = diff_sq.sum(dim=1)
    if sample_weight is None:
        return row_loss.mean()
    return (row_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def compute_blended_target(student_logits, teacher_logits, alpha):
    return alpha * teacher_logits + (1.0 - alpha) * student_logits.detach()


def _get_gt_mask(logits, target):
    return torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()


def _get_other_mask(logits, target):
    return torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()


def _cat_mask(prob, gt_mask, other_mask):
    gt_prob = (prob * gt_mask).sum(dim=1, keepdim=True)
    other_prob = (prob * other_mask).sum(dim=1, keepdim=True)
    return torch.cat([gt_prob, other_prob], dim=1)


def compute_dkd_loss(student_logits, teacher_logits, label, temperature, alpha, beta):
    gt_mask = _get_gt_mask(student_logits, label)
    other_mask = _get_other_mask(student_logits, label)

    student_prob = F.softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(teacher_logits / temperature, dim=1)
    student_cat = _cat_mask(student_prob, gt_mask, other_mask).clamp_min(1e-12)
    teacher_cat = _cat_mask(teacher_prob, gt_mask, other_mask).clamp_min(1e-12)

    loss_tckd = F.kl_div(student_cat.log(), teacher_cat, reduction='batchmean') * (temperature ** 2)

    large_negative = 1000.0
    masked_student = student_logits / temperature - large_negative * gt_mask.float()
    masked_teacher = teacher_logits / temperature - large_negative * gt_mask.float()
    loss_nckd = F.kl_div(
        F.log_softmax(masked_student, dim=1),
        F.softmax(masked_teacher, dim=1),
        reduction='batchmean',
    ) * (temperature ** 2)
    return alpha * loss_tckd + beta * loss_nckd


def compute_shared_target(student_logits, teacher_logits, temperature, variant, eps, detach_student=True):
    teacher_prob = F.softmax(teacher_logits / temperature, dim=1)
    student_source = student_logits.detach() if detach_student else student_logits
    student_prob = F.softmax(student_source / temperature, dim=1)

    if variant != 'geom_mean':
        raise NotImplementedError('Unsupported shared target variant {}'.format(variant))

    shared_raw = torch.sqrt((teacher_prob * student_prob).clamp_min(eps))
    return shared_raw / shared_raw.sum(dim=1, keepdim=True).clamp_min(eps)


def compute_prob_kd_loss(student_logits, target_prob, temperature):
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        target_prob,
        reduction='batchmean',
    ) * (temperature ** 2)


def compute_prob_kd_loss_weighted(student_logits, target_prob, temperature, sample_weight=None):
    loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        target_prob,
        reduction='none',
    ).sum(dim=1) * (temperature ** 2)
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def compute_logit_kd_loss_weighted(student_logits, teacher_logits, temperature, sample_weight=None):
    loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction='none',
    ).sum(dim=1) * (temperature ** 2)
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def compute_krc_score(student_scores, teacher_scores):
    student_scores = student_scores.detach()
    teacher_scores = teacher_scores.detach()
    num_classes = student_scores.shape[1]
    if num_classes < 2:
        return student_scores.new_ones(student_scores.shape[0])

    student_diff = student_scores.unsqueeze(2) - student_scores.unsqueeze(1)
    teacher_diff = teacher_scores.unsqueeze(2) - teacher_scores.unsqueeze(1)
    sign_product = torch.sign(student_diff) * torch.sign(teacher_diff)
    upper_mask = torch.triu(
        torch.ones(num_classes, num_classes, device=student_scores.device, dtype=torch.bool),
        diagonal=1,
    )
    pair_sum = sign_product[:, upper_mask].sum(dim=1)
    return pair_sum / float(num_classes * (num_classes - 1))


def build_krc_gate(student_scores, teacher_scores, threshold):
    krc_score = compute_krc_score(student_scores, teacher_scores)
    return (krc_score > threshold).float(), krc_score


def merge_sample_weights(base_weight, gate_weight):
    if gate_weight is None:
        return base_weight
    if base_weight is None:
        return gate_weight
    return base_weight * gate_weight


def compute_similarity_distribution(feat, prototypes, tau):
    feat = F.normalize(feat, dim=1)
    prototypes = F.normalize(prototypes.clamp_min(1e-12), dim=1)
    return torch.matmul(feat, prototypes.t()) / tau


def compute_feature_consensus_loss(student_feat, teacher_feat, student_proto, teacher_proto, tau,
                                   sample_weight=None, variant='shared_consensus'):
    student_logits = compute_similarity_distribution(student_feat, student_proto, tau)
    with torch.no_grad():
        teacher_logits = compute_similarity_distribution(teacher_feat, teacher_proto, tau)
        if variant == 'shared_consensus':
            student_detached_logits = compute_similarity_distribution(student_feat.detach(), student_proto, tau)
            teacher_prob = F.softmax(teacher_logits, dim=1)
            student_prob = F.softmax(student_detached_logits, dim=1)
            target_prob = torch.sqrt((teacher_prob * student_prob).clamp_min(1e-8))
            target_prob = target_prob / target_prob.sum(dim=1, keepdim=True).clamp_min(1e-8)
        elif variant == 'raw_teacher':
            target_prob = F.softmax(teacher_logits, dim=1)
        else:
            raise NotImplementedError('Unsupported feature_consensus_variant {}'.format(variant))
    loss = F.kl_div(
        F.log_softmax(student_logits, dim=1),
        target_prob,
        reduction='none',
    ).sum(dim=1)
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def resolve_scope_weight(scope, weight_a, weight_v):
    if scope == 'audio_only':
        return weight_a, None
    if scope == 'visual_only':
        return None, weight_v
    if scope == 'both':
        return weight_a, weight_v
    raise NotImplementedError('Unsupported scope {}'.format(scope))


def evaluate_predictions(prediction, label, stats):
    for idx in range(label.shape[0]):
        pred = np.argmax(prediction[idx].cpu().data.numpy())
        gt = label[idx].cpu().item()
        stats['num'][gt] += 1.0
        if gt == pred:
            stats['acc'][gt] += 1.0


def update_train_modes(a_s_model, v_s_model, fd_filters, task_heads, align_module):
    a_s_model.train()
    v_s_model.train()
    fd_filters.train()
    task_heads.train()
    if align_module is not None:
        align_module.train()
        if isinstance(align_module, FrozenTeacherHeadAlign):
            align_module.visual_teacher_classifier.eval()
            align_module.audio_teacher_classifier.eval()


def compute_shared_head_align_loss(args, align_heads, label, weight_a, weight_v,
                                   a_s_low, a_s_high, v_s_low, v_s_high,
                                   a_t_low, a_t_high, v_t_low, v_t_high):
    num_classes = get_num_classes(args.dataset)
    del num_classes

    scope = args.align_entropy_scope if args.align_entropy_kd else None
    teacher_weight_a = weight_a if scope in ['teacher_only', 'all'] else None
    student_weight_a = weight_a if scope in ['student_only', 'all'] else None
    teacher_weight_v = weight_v if scope in ['teacher_only', 'all'] else None
    student_weight_v = weight_v if scope in ['student_only', 'all'] else None

    loss_align_a = label.new_zeros((), dtype=torch.float32)
    loss_align_v = label.new_zeros((), dtype=torch.float32)
    audio_use_student = args.align_source_scope in [
        'both',
        'student_only',
        'audio_student_visual_teacher',
    ]
    audio_use_teacher = args.align_source_scope in [
        'both',
        'teacher_only',
        'audio_teacher_visual_student',
    ]
    visual_use_student = args.align_source_scope in [
        'both',
        'student_only',
        'audio_teacher_visual_student',
    ]
    visual_use_teacher = args.align_source_scope in [
        'both',
        'teacher_only',
        'audio_student_visual_teacher',
        'audio_none_visual_teacher',
    ]

    if audio_use_student:
        loss_align_a = loss_align_a + (
            weighted_cross_entropy(align_heads['cls_align_a_low'](a_s_low), label, student_weight_a) +
            weighted_cross_entropy(align_heads['cls_align_a_high'](a_s_high), label, student_weight_a)
        )
    if visual_use_student:
        loss_align_v = loss_align_v + (
            weighted_cross_entropy(align_heads['cls_align_v_low'](v_s_low), label, student_weight_v) +
            weighted_cross_entropy(align_heads['cls_align_v_high'](v_s_high), label, student_weight_v)
        )
    if audio_use_teacher:
        loss_align_a = loss_align_a + (
            weighted_cross_entropy(align_heads['cls_align_a_low'](v_t_low), label, teacher_weight_a) +
            weighted_cross_entropy(align_heads['cls_align_a_high'](v_t_high), label, teacher_weight_a)
        )
    if visual_use_teacher:
        loss_align_v = loss_align_v + (
            weighted_cross_entropy(align_heads['cls_align_v_low'](a_t_low), label, teacher_weight_v) +
            weighted_cross_entropy(align_heads['cls_align_v_high'](a_t_high), label, teacher_weight_v)
        )
    return loss_align_a, loss_align_v


def compute_shared_head_base_align_loss(args, align_heads, label, weight_a, weight_v,
                                        audio_student_feat, visual_student_feat,
                                        audio_teacher_feat, visual_teacher_feat):
    student_weight_a = None
    student_weight_v = None
    teacher_weight_a = None
    teacher_weight_v = None
    if args.align_entropy_kd and args.align_entropy_scope in ['student_only', 'all']:
        student_weight_a = weight_a
        student_weight_v = weight_v
    if args.align_entropy_kd and args.align_entropy_scope in ['teacher_only', 'all']:
        teacher_weight_a = weight_a
        teacher_weight_v = weight_v

    loss_align_a = label.new_zeros((), dtype=torch.float32)
    loss_align_v = label.new_zeros((), dtype=torch.float32)
    audio_use_student = args.align_source_scope in [
        'both',
        'student_only',
        'audio_student_visual_teacher',
    ]
    audio_use_teacher = args.align_source_scope in [
        'both',
        'teacher_only',
        'audio_teacher_visual_student',
    ]
    visual_use_student = args.align_source_scope in [
        'both',
        'student_only',
        'audio_teacher_visual_student',
    ]
    visual_use_teacher = args.align_source_scope in [
        'both',
        'teacher_only',
        'audio_student_visual_teacher',
        'audio_none_visual_teacher',
    ]

    if audio_use_student:
        loss_align_a = loss_align_a + weighted_cross_entropy(
            align_heads['cls_align_a_base'](audio_student_feat), label, student_weight_a
        )
    if visual_use_student:
        loss_align_v = loss_align_v + weighted_cross_entropy(
            align_heads['cls_align_v_base'](visual_student_feat), label, student_weight_v
        )
    if audio_use_teacher:
        loss_align_a = loss_align_a + weighted_cross_entropy(
            align_heads['cls_align_a_base'](visual_teacher_feat), label, teacher_weight_a
        )
    if visual_use_teacher:
        loss_align_v = loss_align_v + weighted_cross_entropy(
            align_heads['cls_align_v_base'](audio_teacher_feat), label, teacher_weight_v
        )
    return loss_align_a, loss_align_v


def compute_frozen_teacher_head_align_loss(args, teacher_align, label, weight_a, weight_v,
                                           audio_student, visual_student):
    sample_weight_a = None
    sample_weight_v = None
    if args.align_entropy_kd and args.align_entropy_scope in ['student_only', 'all']:
        sample_weight_a = weight_a
        sample_weight_v = weight_v

    loss_align_a = weighted_cross_entropy(
        teacher_align.forward_audio(audio_student['cls_feat']), label, sample_weight_a
    )
    loss_align_v = weighted_cross_entropy(
        teacher_align.forward_visual(visual_student['cls_feat']), label, sample_weight_v
    )
    return loss_align_a, loss_align_v


def train_epoch(args, epoch, a_s_model, v_s_model, a_t_model, v_t_model, fd_filters,
                task_heads, align_module, prototype_bank, device, dataloader, optimizer,
                logit_kd_criterion=None, audio_baseline_ref=None,
                visual_baseline_ref=None, baseline_kl_criterion=None):
    update_train_modes(a_s_model, v_s_model, fd_filters, task_heads, align_module)
    a_t_model.eval()
    v_t_model.eval()

    total_loss = 0.0
    total_loss_a = 0.0
    total_loss_v = 0.0
    total_entropy_a = 0.0
    total_entropy_v = 0.0
    component_sums = {
        'loss_task_a': 0.0,
        'loss_task_v': 0.0,
        'loss_align_a': 0.0,
        'loss_align_v': 0.0,
        'loss_feat_a': 0.0,
        'loss_feat_v': 0.0,
        'loss_logit_a': 0.0,
        'loss_logit_v': 0.0,
        'loss_base_a': 0.0,
        'loss_base_v': 0.0,
        'loss_proto_a': 0.0,
        'loss_proto_v': 0.0,
        'loss_a_total': 0.0,
        'loss_v_total': 0.0,
        'loss_total': 0.0,
        'krc_logit_gate_a': 0.0,
        'krc_logit_gate_v': 0.0,
        'krc_proto_gate_a': 0.0,
        'krc_proto_gate_v': 0.0,
        'krc_logit_score_a': 0.0,
        'krc_logit_score_v': 0.0,
        'krc_proto_score_a': 0.0,
        'krc_proto_score_v': 0.0,
    }
    sc_proto_active = epoch >= args.sc_proto_warmup_epochs
    sc_proto_entropy_active = epoch >= args.sc_proto_entropy_warmup_epochs
    sc_weight_a = args.logit_kd_weight_a if sc_proto_active else 0.0
    sc_weight_v = args.logit_kd_weight_v if sc_proto_active else 0.0
    proto_weight_coeff_a = args.feature_consensus_weight_a if sc_proto_active else 0.0
    proto_weight_coeff_v = args.feature_consensus_weight_v if sc_proto_active else 0.0
    current_logit_entropy_kd = args.logit_entropy_kd and sc_proto_entropy_active
    current_feature_consensus_entropy_kd = (
        args.feature_consensus_entropy_kd and sc_proto_entropy_active
    )

    adjust_lr(lr=args.learning_rate, iter=epoch, optimizer=optimizer)
    for batch_idx, (spec, image, label) in enumerate(tqdm.tqdm(dataloader)):
        if args.max_train_batches > 0 and batch_idx >= args.max_train_batches:
            break
        spec = spec.to(device)
        image = image.to(device)
        label = label.to(device)
        batch_size = label.shape[0]

        with torch.no_grad():
            audio_teacher = a_t_model.distill_bundle(spec.unsqueeze(1).float())
            visual_teacher = v_t_model.distill_bundle(image.float(), batch_size)
            audio_baseline_logits = None
            visual_baseline_logits = None
            if audio_baseline_ref is not None:
                _, audio_baseline_logits = audio_baseline_ref(spec.unsqueeze(1).float())
            if visual_baseline_ref is not None:
                _, visual_baseline_logits = visual_baseline_ref(image.float(), batch_size)

        optimizer.zero_grad()

        audio_student = a_s_model.distill_bundle(spec.unsqueeze(1).float())
        visual_student = v_s_model.distill_bundle(image.float(), batch_size)

        a_s_low = a_s_high = a_t_low = a_t_high = None
        v_s_low = v_s_high = v_t_low = v_t_high = None
        if args.align_variant != 'shared_head_base':
            a_s_low, a_s_high = fd_filters['audio'](audio_student['feat_vec'])
            a_t_low, a_t_high = fd_filters['audio'](audio_teacher['feat_vec'])
            v_s_low, v_s_high = fd_filters['visual'](visual_student['feat_vec'])
            v_t_low, v_t_high = fd_filters['visual'](visual_teacher['feat_vec'])

        if prototype_bank is not None:
            prototype_bank.update_bank('audio_student', audio_student['feat_vec'], label)
            prototype_bank.update_bank('visual_student', visual_student['feat_vec'], label)
            prototype_bank.update_bank('audio_teacher', audio_teacher['feat_vec'], label)
            prototype_bank.update_bank('visual_teacher', visual_teacher['feat_vec'], label)

        weight_a = None
        weight_v = None
        if (
            args.entropy_kd or args.align_entropy_kd or current_logit_entropy_kd or
            args.baseline_kl_entropy_kd or current_feature_consensus_entropy_kd
        ):
            num_classes = get_num_classes(args.dataset)
            weight_a, entropy_a = build_entropy_weight(audio_student['logits'], label, num_classes)
            weight_v, entropy_v = build_entropy_weight(visual_student['logits'], label, num_classes)
            total_entropy_a += entropy_a.mean().item()
            total_entropy_v += entropy_v.mean().item()

        logit_krc_gate_a = None
        logit_krc_gate_v = None
        logit_krc_score_a = None
        logit_krc_score_v = None
        if args.krc_gate_logit and args.logit_kd_variant != 'none':
            logit_krc_gate_a, logit_krc_score_a = build_krc_gate(
                audio_student['logits'], visual_teacher['logits'], args.krc_threshold
            )
            logit_krc_gate_v, logit_krc_score_v = build_krc_gate(
                visual_student['logits'], audio_teacher['logits'], args.krc_threshold
            )

        proto_krc_gate_a = None
        proto_krc_gate_v = None
        proto_krc_score_a = None
        proto_krc_score_v = None
        if args.krc_gate_proto and prototype_bank is not None and args.feature_consensus:
            proto_student_logits_a = compute_similarity_distribution(
                audio_student['feat_vec'].detach(),
                prototype_bank.get_bank('audio_student'),
                args.feature_consensus_tau,
            )
            proto_teacher_logits_a = compute_similarity_distribution(
                visual_teacher['feat_vec'],
                prototype_bank.get_bank('visual_teacher'),
                args.feature_consensus_tau,
            )
            proto_student_logits_v = compute_similarity_distribution(
                visual_student['feat_vec'].detach(),
                prototype_bank.get_bank('visual_student'),
                args.feature_consensus_tau,
            )
            proto_teacher_logits_v = compute_similarity_distribution(
                audio_teacher['feat_vec'],
                prototype_bank.get_bank('audio_teacher'),
                args.feature_consensus_tau,
            )
            proto_krc_gate_a, proto_krc_score_a = build_krc_gate(
                proto_student_logits_a, proto_teacher_logits_a, args.krc_threshold
            )
            proto_krc_gate_v, proto_krc_score_v = build_krc_gate(
                proto_student_logits_v, proto_teacher_logits_v, args.krc_threshold
            )

        if args.align_variant == 'shared_head_base':
            loss_task_a = (
                F.cross_entropy(audio_student['logits'], label) +
                F.cross_entropy(task_heads['cls_task_a_base'](audio_student['feat_vec']), label)
            )
            loss_task_v = (
                F.cross_entropy(visual_student['logits'], label) +
                F.cross_entropy(task_heads['cls_task_v_base'](visual_student['feat_vec']), label)
            )
        else:
            loss_task_a = (
                F.cross_entropy(audio_student['logits'], label) +
                F.cross_entropy(task_heads['cls_task_a_low'](a_s_low), label) +
                F.cross_entropy(task_heads['cls_task_a_high'](a_s_high), label)
            )
            loss_task_v = (
                F.cross_entropy(visual_student['logits'], label) +
                F.cross_entropy(task_heads['cls_task_v_low'](v_s_low), label) +
                F.cross_entropy(task_heads['cls_task_v_high'](v_s_high), label)
            )

        if args.align_variant == 'shared_head':
            loss_align_a, loss_align_v = compute_shared_head_align_loss(
                args, align_module, label, weight_a, weight_v,
                a_s_low, a_s_high, v_s_low, v_s_high,
                a_t_low, a_t_high, v_t_low, v_t_high
            )
        elif args.align_variant == 'shared_head_base':
            loss_align_a, loss_align_v = compute_shared_head_base_align_loss(
                args, align_module, label, weight_a, weight_v,
                audio_student['feat_vec'], visual_student['feat_vec'],
                audio_teacher['feat_vec'], visual_teacher['feat_vec']
            )
        elif args.align_variant == 'frozen_teacher_head':
            loss_align_a, loss_align_v = compute_frozen_teacher_head_align_loss(
                args, align_module, label, weight_a, weight_v, audio_student, visual_student
            )
        else:
            raise NotImplementedError('Unknown align_variant {}'.format(args.align_variant))

        loss_feat_a = weighted_sp_loss(audio_student['feat_vec'], visual_teacher['feat_vec'], weight_a if args.entropy_kd else None)
        loss_feat_v = weighted_sp_loss(visual_student['feat_vec'], audio_teacher['feat_vec'], weight_v if args.entropy_kd else None)

        loss_logit_a = audio_student['logits'].new_zeros(())
        loss_logit_v = visual_student['logits'].new_zeros(())
        if args.logit_kd_variant == 'blended_teacher':
            target_a = compute_blended_target(audio_student['logits'], visual_teacher['logits'], args.blend_alpha)
            target_v = compute_blended_target(visual_student['logits'], audio_teacher['logits'], args.blend_alpha)
            loss_logit_a = logit_kd_criterion(audio_student['logits'], target_a)
            loss_logit_v = logit_kd_criterion(visual_student['logits'], target_v)
        elif args.logit_kd_variant == 'dkd':
            loss_logit_a = compute_dkd_loss(
                audio_student['logits'],
                visual_teacher['logits'],
                label,
                args.logit_kd_T,
                args.dkd_alpha,
                args.dkd_beta,
            )
            loss_logit_v = compute_dkd_loss(
                visual_student['logits'],
                audio_teacher['logits'],
                label,
                args.logit_kd_T,
                args.dkd_alpha,
                args.dkd_beta,
            )
        elif args.logit_kd_variant == 'shared_consensus':
            target_a = compute_shared_target(
                audio_student['logits'],
                visual_teacher['logits'],
                args.logit_kd_T,
                args.shared_target_variant,
                args.shared_target_eps,
                detach_student=args.shared_target_detach_student,
            )
            target_v = compute_shared_target(
                visual_student['logits'],
                audio_teacher['logits'],
                args.logit_kd_T,
                args.shared_target_variant,
                args.shared_target_eps,
                detach_student=args.shared_target_detach_student,
            )
            logit_weight_a = None
            logit_weight_v = None
            if current_logit_entropy_kd:
                logit_weight_a, logit_weight_v = resolve_scope_weight(
                    args.logit_entropy_scope, weight_a, weight_v
                )
            logit_weight_a = merge_sample_weights(logit_weight_a, logit_krc_gate_a)
            logit_weight_v = merge_sample_weights(logit_weight_v, logit_krc_gate_v)
            loss_logit_a = compute_prob_kd_loss_weighted(
                audio_student['logits'], target_a, args.logit_kd_T, logit_weight_a
            )
            loss_logit_v = compute_prob_kd_loss_weighted(
                visual_student['logits'], target_v, args.logit_kd_T, logit_weight_v
            )
        elif args.logit_kd_variant == 'raw_teacher':
            logit_weight_a = None
            logit_weight_v = None
            if current_logit_entropy_kd:
                logit_weight_a, logit_weight_v = resolve_scope_weight(
                    args.logit_entropy_scope, weight_a, weight_v
                )
            logit_weight_a = merge_sample_weights(logit_weight_a, logit_krc_gate_a)
            logit_weight_v = merge_sample_weights(logit_weight_v, logit_krc_gate_v)
            loss_logit_a = compute_logit_kd_loss_weighted(
                audio_student['logits'], visual_teacher['logits'], args.logit_kd_T, logit_weight_a
            )
            loss_logit_v = compute_logit_kd_loss_weighted(
                visual_student['logits'], audio_teacher['logits'], args.logit_kd_T, logit_weight_v
            )

        loss_base_a = audio_student['logits'].new_zeros(())
        loss_base_v = visual_student['logits'].new_zeros(())
        if args.baseline_kl:
            base_weight_a = None
            base_weight_v = None
            if args.baseline_kl_entropy_kd:
                base_weight_a, base_weight_v = resolve_scope_weight(
                    args.baseline_kl_entropy_scope, weight_a, weight_v
                )
            loss_base_a = compute_logit_kd_loss_weighted(
                audio_student['logits'], audio_baseline_logits, args.baseline_kl_T, base_weight_a
            )
            loss_base_v = compute_logit_kd_loss_weighted(
                visual_student['logits'], visual_baseline_logits, args.baseline_kl_T, base_weight_v
            )

        loss_proto_a = audio_student['logits'].new_zeros(())
        loss_proto_v = visual_student['logits'].new_zeros(())
        if prototype_bank is not None and args.feature_consensus:
            proto_weight_a = None
            proto_weight_v = None
            if current_feature_consensus_entropy_kd:
                proto_weight_a, proto_weight_v = resolve_scope_weight(
                    args.feature_consensus_scope, weight_a, weight_v
                )
            proto_weight_a = merge_sample_weights(proto_weight_a, proto_krc_gate_a)
            proto_weight_v = merge_sample_weights(proto_weight_v, proto_krc_gate_v)
            loss_proto_a = compute_feature_consensus_loss(
                audio_student['feat_vec'],
                visual_teacher['feat_vec'],
                prototype_bank.get_bank('audio_student'),
                prototype_bank.get_bank('visual_teacher'),
                args.feature_consensus_tau,
                proto_weight_a,
                args.feature_consensus_variant,
            )
            loss_proto_v = compute_feature_consensus_loss(
                visual_student['feat_vec'],
                audio_teacher['feat_vec'],
                prototype_bank.get_bank('visual_student'),
                prototype_bank.get_bank('audio_teacher'),
                args.feature_consensus_tau,
                proto_weight_v,
                args.feature_consensus_variant,
            )

        loss_a = (
            loss_task_a + args.align_weight * loss_align_a + args.feature_kd_weight * loss_feat_a +
            sc_weight_a * loss_logit_a + args.baseline_kl_weight_a * loss_base_a +
            proto_weight_coeff_a * loss_proto_a
        )
        loss_v = (
            loss_task_v + args.align_weight * loss_align_v + args.feature_kd_weight * loss_feat_v +
            sc_weight_v * loss_logit_v + args.baseline_kl_weight_v * loss_base_v +
            proto_weight_coeff_v * loss_proto_v
        )
        loss = loss_a + loss_v

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_loss_a += loss_a.item()
        total_loss_v += loss_v.item()
        component_sums['loss_task_a'] += loss_task_a.item()
        component_sums['loss_task_v'] += loss_task_v.item()
        component_sums['loss_align_a'] += loss_align_a.item()
        component_sums['loss_align_v'] += loss_align_v.item()
        component_sums['loss_feat_a'] += loss_feat_a.item()
        component_sums['loss_feat_v'] += loss_feat_v.item()
        component_sums['loss_logit_a'] += loss_logit_a.item()
        component_sums['loss_logit_v'] += loss_logit_v.item()
        component_sums['loss_base_a'] += loss_base_a.item()
        component_sums['loss_base_v'] += loss_base_v.item()
        component_sums['loss_proto_a'] += loss_proto_a.item()
        component_sums['loss_proto_v'] += loss_proto_v.item()
        component_sums['loss_a_total'] += loss_a.item()
        component_sums['loss_v_total'] += loss_v.item()
        component_sums['loss_total'] += loss.item()
        if logit_krc_gate_a is not None:
            component_sums['krc_logit_gate_a'] += logit_krc_gate_a.mean().item()
            component_sums['krc_logit_gate_v'] += logit_krc_gate_v.mean().item()
            component_sums['krc_logit_score_a'] += logit_krc_score_a.mean().item()
            component_sums['krc_logit_score_v'] += logit_krc_score_v.mean().item()
        if proto_krc_gate_a is not None:
            component_sums['krc_proto_gate_a'] += proto_krc_gate_a.mean().item()
            component_sums['krc_proto_gate_v'] += proto_krc_gate_v.mean().item()
            component_sums['krc_proto_score_a'] += proto_krc_score_a.mean().item()
            component_sums['krc_proto_score_v'] += proto_krc_score_v.mean().item()

    denom = max(len(dataloader), 1)
    component_means = {key: value / denom for key, value in component_sums.items()}
    return (
        total_loss / denom,
        total_loss_a / denom,
        total_loss_v / denom,
        total_entropy_a / denom,
        total_entropy_v / denom,
        component_means,
    )


def valid(args, a_s_model, v_s_model, fd_filters, task_heads, device, dataloader):
    softmax = nn.Softmax(dim=1)
    n_classes = get_num_classes(args.dataset)

    with torch.no_grad():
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

        for batch_idx, (spec, image, label) in enumerate(dataloader):
            if args.max_eval_batches > 0 and batch_idx >= args.max_eval_batches:
                break
            spec = spec.to(device)
            image = image.to(device)
            label = label.to(device)
            batch_size = label.shape[0]

            audio_student = a_s_model.distill_bundle(spec.unsqueeze(1).float())
            visual_student = v_s_model.distill_bundle(image.float(), batch_size)

            if args.align_variant == 'shared_head_base':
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

    return {
        'acc_a_main': summarize('audio_main'),
        'acc_v_main': summarize('visual_main'),
        'acc_a_low': summarize('audio_low'),
        'acc_a_high': summarize('audio_high'),
        'acc_v_low': summarize('visual_low'),
        'acc_v_high': summarize('visual_high'),
    }


def build_checkpoint(epoch, args, tracked_metrics, a_s_model, v_s_model, fd_filters,
                     task_heads, align_module, prototype_bank, optimizer, selected_by):
    align_state = {}
    if align_module is not None:
        align_state = align_module.state_dict()
    return {
        'epoch': epoch,
        'config': dict(vars(args)),
        'tracked_metrics': copy.deepcopy(tracked_metrics),
        'selected_by': selected_by,
        'audio_student': a_s_model.state_dict(),
        'visual_student': v_s_model.state_dict(),
        'fd_filter': {
            'audio': fd_filters['audio'].state_dict(),
            'visual': fd_filters['visual'].state_dict(),
        },
        'heads': task_heads.state_dict(),
        'align_state': align_state,
        'prototype_bank': {} if prototype_bank is None else prototype_bank.state_dict(),
        'optimizer': optimizer.state_dict(),
    }


def make_run_name(args):
    def weight_tag(prefix, audio, visual):
        if audio == visual:
            return prefix + str(audio).replace('.', 'p')
        return '{}a{}v{}'.format(prefix, audio, visual).replace('.', 'p')

    time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    logit_variant = {
        'none': 'n',
        'blended_teacher': 'blend',
        'dkd': 'dkd',
        'shared_consensus': 'scons',
        'raw_teacher': 'raw',
    }[args.logit_kd_variant]
    align_variant = {
        'shared_head': 'sh',
        'shared_head_base': 'shb',
        'frozen_teacher_head': 'fth',
    }[args.align_variant]
    def short_scope(scope):
        return {
            'teacher_only': 'to',
            'student_only': 'so',
            'audio_student_visual_teacher': 'svt',
            'audio_teacher_visual_student': 'tvs',
            'audio_none_visual_teacher': 'nvt',
            'all': 'all',
            'audio_only': 'ao',
            'visual_only': 'vo',
            'both': 'b',
        }[scope]
    parts = [
        'model-{}'.format(args.dataset),
        'astudy',
        'f{}{}'.format(args.feature_kd[0], args.feature_source[0]),
        'e{}'.format(int(args.entropy_kd)),
        'l{}'.format(logit_variant),
        weight_tag('lw', args.logit_kd_weight_a, args.logit_kd_weight_v),
        'le{}'.format(int(args.logit_entropy_kd)),
        'ls{}'.format(short_scope(args.logit_entropy_scope)),
        'b{}'.format(int(args.baseline_kl)),
        'ba{}'.format(str(args.baseline_kl_weight_a).replace('.', 'p')),
        'bv{}'.format(str(args.baseline_kl_weight_v).replace('.', 'p')),
        'be{}'.format(int(args.baseline_kl_entropy_kd)),
        'bs{}'.format(short_scope(args.baseline_kl_entropy_scope)),
        'pc{}'.format(int(args.feature_consensus)),
        'pe{}'.format(int(args.feature_consensus_entropy_kd)),
        'ps{}'.format(short_scope(args.feature_consensus_scope)),
        'a{}'.format(align_variant),
        'aw{}'.format(str(args.align_weight).replace('.', 'p')),
        'ac{}'.format(short_scope(args.align_source_scope)),
        'ae{}'.format(int(args.align_entropy_kd)),
        'as{}'.format(short_scope(args.align_entropy_scope)),
        'n{}'.format(args.num_frame),
        'bz{}'.format(args.batch_size),
        'lr{}'.format(str(args.learning_rate).replace('.', 'p')),
        'i{}'.format(args.student_init[0]),
    ]
    if args.logit_kd_variant == 'blended_teacher':
        parts.append('a{}'.format(str(args.blend_alpha).replace('.', 'p')))
    if args.logit_kd_variant == 'dkd':
        parts.append('da{}'.format(str(args.dkd_alpha).replace('.', 'p')))
        parts.append('db{}'.format(str(args.dkd_beta).replace('.', 'p')))
    if args.logit_kd_variant == 'shared_consensus':
        parts.append('st{}'.format(args.shared_target_variant[0]))
    if args.krc_gate_logit:
        parts.append('krl{}'.format(str(args.krc_threshold).replace('.', 'p').replace('-', 'm')))
    if args.feature_consensus:
        if args.feature_consensus_variant == 'raw_teacher':
            parts.append('pvraw')
        parts.append(weight_tag('pw', args.feature_consensus_weight_a, args.feature_consensus_weight_v))
    if args.krc_gate_proto:
        parts.append('krp{}'.format(str(args.krc_threshold).replace('.', 'p').replace('-', 'm')))
    if args.exp_tag:
        parts.append(args.exp_tag)
    parts.append(time_str)
    return '-'.join(parts)


def init_best_metrics():
    return {
        'epoch': -1,
        'acc_a_main': -1.0,
        'acc_v_main': -1.0,
        'acc_a_low': 0.0,
        'acc_a_high': 0.0,
        'acc_v_low': 0.0,
        'acc_v_high': 0.0,
    }


def main():
    args = get_arguments()
    auto_detect_teacher_paths(args)
    args.use_cuda = torch.cuda.is_available() and not args.no_cuda
    print(args)

    setup_seed(args.random_seed)
    device = torch.device('cuda:' + str(args.gpu) if args.use_cuda else 'cpu')
    num_classes = get_num_classes(args.dataset)

    a_t_model = AClassifier(args)
    v_t_model = VClassifier(args)
    a_t_model.load_state_dict(torch.load(args.audio_teacher_path, map_location=device)['model'])
    v_t_model.load_state_dict(torch.load(args.visual_teacher_path, map_location=device)['model'])
    a_t_model.to(device)
    v_t_model.to(device)
    a_t_model.eval()
    v_t_model.eval()
    for param in a_t_model.parameters():
        param.requires_grad = False
    for param in v_t_model.parameters():
        param.requires_grad = False

    a_s_model = AClassifier(args)
    v_s_model = VClassifier(args)
    initialize_students(args, a_s_model, v_s_model, device)
    a_s_model.to(device)
    v_s_model.to(device)

    audio_baseline_ref = None
    visual_baseline_ref = None
    if args.baseline_kl:
        audio_baseline_ref = load_reference_model(args.audio_baseline_ref_path, AClassifier(args), device)
        visual_baseline_ref = load_reference_model(args.visual_baseline_ref_path, VClassifier(args), device)

    fd_filters = nn.ModuleDict({'audio': FDFilter(), 'visual': FDFilter()}).to(device)
    task_heads = build_task_heads(num_classes).to(device)

    if args.align_variant in ['shared_head', 'shared_head_base']:
        align_module = build_shared_align_heads(num_classes).to(device)
    else:
        align_module = FrozenTeacherHeadAlign(a_t_model, v_t_model).to(device)
    prototype_bank = (
        PrototypeBank(num_classes, args.embed_dim, momentum=args.prototype_momentum).to(device)
        if args.feature_consensus else None
    )

    train_dataset, test_dataset = build_datasets(args)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=True,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=False,
    )

    optimizer_modules = [a_s_model, v_s_model, fd_filters, task_heads, align_module]
    optimizer = build_optimizer(args, optimizer_modules)
    logit_kd_criterion = DistillKL(args.logit_kd_T) if args.logit_kd_variant != 'none' else None
    baseline_kl_criterion = DistillKL(args.baseline_kl_T) if args.baseline_kl else None

    if not args.train:
        print('No action taken. Use --train to launch training.')
        return

    run_name = make_run_name(args)
    save_dir = os.path.join(args.ckpt_path, 'FD_alignstudy', run_name)
    log_dir = os.path.join(args.logs_path, 'FD_alignstudy')
    ensure_dir(save_dir)
    ensure_dir(log_dir)
    log_file = os.path.join(log_dir, 'train_loss-{}.txt'.format(run_name))

    append_log(log_file, '# config {}'.format(dict(vars(args))))

    best_audio_metrics = init_best_metrics()
    best_visual_metrics = init_best_metrics()

    for epoch in range(args.epochs):
        print('Epoch: {}: '.format(epoch))
        start = time.time()
        batch_loss, batch_loss_a, batch_loss_v, avg_entropy_a, avg_entropy_v, component_means = train_epoch(
            args, epoch, a_s_model, v_s_model, a_t_model, v_t_model, fd_filters,
            task_heads, align_module, prototype_bank, device, train_dataloader, optimizer,
            logit_kd_criterion=logit_kd_criterion,
            audio_baseline_ref=audio_baseline_ref,
            visual_baseline_ref=visual_baseline_ref,
            baseline_kl_criterion=baseline_kl_criterion,
        )
        elapsed = time.time() - start
        print('per epoch time: ', elapsed)
        metrics = valid(args, a_s_model, v_s_model, fd_filters, task_heads, device, test_dataloader)
        print('epoch: ', epoch, 'loss: ', batch_loss, batch_loss_a, batch_loss_v)
        print('epoch: ', epoch, 'acc_a_main: ', metrics['acc_a_main'], 'acc_v_main: ', metrics['acc_v_main'])
        print('aux acc:', metrics['acc_a_low'], metrics['acc_a_high'], metrics['acc_v_low'], metrics['acc_v_high'])
        print('avg entropy:', avg_entropy_a, avg_entropy_v)
        append_log(
            log_file,
            '{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}'.format(
                epoch,
                batch_loss,
                batch_loss_a,
                batch_loss_v,
                metrics['acc_a_main'],
                metrics['acc_v_main'],
                metrics['acc_a_low'],
                metrics['acc_a_high'],
                metrics['acc_v_low'],
                metrics['acc_v_high'],
                avg_entropy_a,
                avg_entropy_v,
            )
        )
        if epoch < 10:
            append_log(
                log_file,
                '# loss_breakdown {}'.format(json.dumps({
                    'epoch': epoch,
                    'component_means': component_means,
                }, sort_keys=True))
            )

        if metrics['acc_a_main'] > best_audio_metrics['acc_a_main']:
            best_audio_metrics.update(metrics)
            best_audio_metrics['epoch'] = epoch
            print('Saving best audio checkpoint....')
            torch.save(
                build_checkpoint(
                    epoch, args,
                    {
                        'best_audio_metrics': best_audio_metrics,
                        'best_visual_metrics': best_visual_metrics,
                    },
                    a_s_model, v_s_model, fd_filters, task_heads, align_module, prototype_bank, optimizer,
                    selected_by='audio',
                ),
                os.path.join(save_dir, 'best_audio.pt'),
            )
            print('Saved best audio checkpoint!!!')

        if metrics['acc_v_main'] > best_visual_metrics['acc_v_main']:
            best_visual_metrics.update(metrics)
            best_visual_metrics['epoch'] = epoch
            print('Saving best visual checkpoint....')
            torch.save(
                build_checkpoint(
                    epoch, args,
                    {
                        'best_audio_metrics': best_audio_metrics,
                        'best_visual_metrics': best_visual_metrics,
                    },
                    a_s_model, v_s_model, fd_filters, task_heads, align_module, prototype_bank, optimizer,
                    selected_by='visual',
                ),
                os.path.join(save_dir, 'best_visual.pt'),
            )
            print('Saved best visual checkpoint!!!')

    torch.save(
        build_checkpoint(
            args.epochs - 1, args,
            {
                'best_audio_metrics': best_audio_metrics,
                'best_visual_metrics': best_visual_metrics,
            },
            a_s_model, v_s_model, fd_filters, task_heads, align_module, prototype_bank, optimizer,
            selected_by='last',
        ),
        os.path.join(save_dir, 'last.pt'),
    )
    append_log(log_file, '# best_audio {}'.format(best_audio_metrics))
    append_log(log_file, '# best_visual {}'.format(best_visual_metrics))
    print('best audio metrics:', best_audio_metrics)
    print('best visual metrics:', best_visual_metrics)


if __name__ == '__main__':
    main()
