"""iBOT student with shared identity classification of student and detached teacher CLS."""

import torch
from torch.nn import functional as F
import utils

from .identity import ArcFace


class IdentityStudent(utils.MultiCropWrapper):
    def add_classifier(self, num_classes, margin, scale):
        self.arcface = ArcFace(self.backbone.embed_dim, num_classes, margin, scale)

    def forward(self, images, mask=None, labels=None, teacher_cls=None):
        features, outputs = super().forward(
            images, mask=mask, return_backbone_feat=True
        )
        if labels is None:
            return outputs

        targets = labels.repeat(len(images))

        with torch.cuda.amp.autocast(enabled=False):
            student_logits = self.arcface(features[:, 0].float(), targets)
            student_loss = F.cross_entropy(student_logits, targets)

            if teacher_cls is None:
                raise ValueError('Identity training requires teacher CLS features')
            if teacher_cls.shape != features[:, 0].shape:
                raise ValueError('Student and teacher CLS shapes differ')

            teacher_logits = self.arcface(
                teacher_cls.detach().float(), targets
            )
            teacher_loss = F.cross_entropy(teacher_logits, targets)

            loss = student_loss + teacher_loss

            # 继续记录 Student 的训练分类准确率。
            accuracy = (student_logits.argmax(1) == targets).float().mean()

        return outputs, loss, accuracy
