import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

try:
    from transformers import AutoModel
except Exception as exc:  # pragma: no cover
    AutoModel = None
    TRANSFORMERS_IMPORT_ERROR = exc
else:
    TRANSFORMERS_IMPORT_ERROR = None


class TextClassifier(nn.Module):
    def __init__(self, args, num_classes):
        super().__init__()
        if AutoModel is None:
            raise ImportError(
                'transformers is required for CrisisMMD text models: {}'.format(
                    TRANSFORMERS_IMPORT_ERROR
                )
            )

        self.model_name = args.bert_model_name
        self.text_pooling = getattr(args, 'text_pooling', 'mean')
        self.encoder = AutoModel.from_pretrained(self.model_name)
        hidden_size = self.encoder.config.hidden_size
        self.projector = nn.Linear(hidden_size, args.embed_dim)
        self.classifier = nn.Linear(args.embed_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_features = outputs.last_hidden_state
        if self.text_pooling == 'last_token':
            last_index = attention_mask.long().sum(dim=1).sub(1).clamp(min=0)
            gather_index = last_index.view(-1, 1, 1).expand(-1, 1, token_features.size(-1))
            pooled_feature = token_features.gather(dim=1, index=gather_index).squeeze(1)
        else:
            mask = attention_mask.unsqueeze(-1).float()
            pooled_feature = (token_features * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        feature = self.projector(pooled_feature)
        logits = self.classifier(feature)
        return feature, logits


class ImageClassifier(nn.Module):
    def __init__(self, args, num_classes):
        super().__init__()
        self.backbone = torchvision.models.mobilenet_v2(pretrained=args.pretrained_visual)
        in_features = self.backbone.last_channel
        self.projector = nn.Linear(in_features, args.embed_dim)
        self.classifier = nn.Linear(args.embed_dim, num_classes)

    def forward(self, image):
        feature_map = self.backbone.features(image)
        pooled = F.adaptive_avg_pool2d(feature_map, 1)
        pooled = torch.flatten(pooled, 1)
        feature = self.projector(pooled)
        logits = self.classifier(feature)
        return feature, logits
