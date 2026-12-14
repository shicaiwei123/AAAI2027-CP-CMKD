import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import resnet18, resnet34, resnet101


def _num_classes(dataset):
    if dataset == 'VGGSound':
        return 50
    if dataset == 'CREMAD':
        return 6
    if dataset == 'AVE':
        return 28
    if dataset == 'KINECTSOUND':
        return 33
    raise NotImplementedError('Incorrect dataset name {}'.format(dataset))


class AClassifier(nn.Module):
    def __init__(self, args):
        super(AClassifier, self).__init__()
        n_classes = _num_classes(args.dataset)
        self.net = resnet18(modality='audio')
        self.classifier = nn.Linear(args.embed_dim, n_classes)

    def _encode(self, audio):
        pre_map, cls_map = self.net(audio)
        feat_vec = F.adaptive_avg_pool2d(pre_map, 1)
        feat_vec = torch.flatten(feat_vec, 1)
        cls_feat = F.adaptive_avg_pool2d(cls_map, 1)
        cls_feat = torch.flatten(cls_feat, 1)
        logits = self.classifier(cls_feat)
        return {
            'feat_map': pre_map,
            'cls_map': cls_map,
            'feat_vec': feat_vec,
            'cls_feat': cls_feat,
            'logits': logits,
        }

    def forward(self, audio):
        bundle = self._encode(audio)
        return bundle['feat_vec'], bundle['logits']

    def distill_bundle(self, audio):
        return self._encode(audio)


class VClassifier(nn.Module):
    def __init__(self, args):
        super(VClassifier, self).__init__()
        n_classes = _num_classes(args.dataset)
        self.net = resnet18(modality='visual')
        self.classifier = nn.Linear(args.embed_dim, n_classes)

    @staticmethod
    def _pool_temporal_feature(x, batch_size):
        (_, channels, height, width) = x.size()
        x = x.view(batch_size, -1, channels, height, width)
        x = x.permute(0, 2, 1, 3, 4)
        x = F.adaptive_avg_pool3d(x, 1)
        return torch.flatten(x, 1)

    def _encode(self, visual, batch_size):
        pre_map, cls_map = self.net(visual)
        feat_vec = self._pool_temporal_feature(pre_map, batch_size)
        cls_feat = self._pool_temporal_feature(cls_map, batch_size)
        logits = self.classifier(cls_feat)
        return {
            'feat_map': pre_map,
            'cls_map': cls_map,
            'feat_vec': feat_vec,
            'cls_feat': cls_feat,
            'logits': logits,
        }

    def forward(self, visual, B):
        bundle = self._encode(visual, B)
        return bundle['feat_vec'], bundle['logits']

    def distill_bundle(self, visual, batch_size):
        return self._encode(visual, batch_size)
