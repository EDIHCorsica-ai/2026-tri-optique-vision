"""Classifieur à deux vues (Haut/Bas) avec fusion configurable."""

from __future__ import annotations

import torch
import torch.nn as nn

from model import ARCHS   # training/model.py

FUSIONS = ["late", "concat", "max", "top_only", "bottom_only"]


def build_encoder(arch, pretrained=True):
    """Encodeur = réseau amputé de sa dernière couche linéaire. Renvoie (module, dim)."""
    builder, weights = ARCHS[arch]
    m = builder(weights=weights if pretrained else None)
    if hasattr(m, "classifier"):
        head = m.classifier
        if isinstance(head, nn.Sequential):
            dim = head[-1].in_features
            head[-1] = nn.Identity()
        else:
            dim = head.in_features
            m.classifier = nn.Identity()
    else:
        dim = m.fc.in_features
        m.fc = nn.Identity()
    return m, dim


class TwoViewNet(nn.Module):
    """x: [B, 2, C, H, W] (vue 0 = dessus, vue 1 = dessous) ; mask: [B, 2] (0 = vue absente).

    `top_only` / `bottom_only` sont les références mono-vue, évaluées à l'échelle du fruit
    avec exactement la même chaîne de données que les modèles à deux vues.
    """

    def __init__(self, arch="mobilenet_v3_small", num_classes=3, fusion="concat",
                 shared=True, pretrained=True, dropout=0.2):
        super().__init__()
        assert fusion in FUSIONS, fusion
        self.fusion, self.shared = fusion, shared
        self.encoder_top, dim = build_encoder(arch, pretrained)
        if fusion in ("top_only", "bottom_only"):
            self.encoder_bottom = None
        else:
            self.encoder_bottom = self.encoder_top if shared else build_encoder(arch, pretrained)[0]
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * dim if fusion == "concat" else dim, num_classes)

    def forward(self, x, mask=None):
        if mask is None:
            mask = x.new_ones(x.size(0), 2)

        if self.fusion == "top_only":
            return self.head(self.dropout(self.encoder_top(x[:, 0])))
        if self.fusion == "bottom_only":
            return self.head(self.dropout(self.encoder_top(x[:, 1])))

        f_top = self.encoder_top(x[:, 0])
        f_bot = self.encoder_bottom(x[:, 1])

        if self.fusion == "late":
            l_top, l_bot = self.head(self.dropout(f_top)), self.head(self.dropout(f_bot))
            w = mask / mask.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return l_top * w[:, :1] + l_bot * w[:, 1:]
        if self.fusion == "concat":
            return self.head(self.dropout(torch.cat([f_top * mask[:, :1], f_bot * mask[:, 1:]], 1)))
        return self.head(self.dropout(torch.maximum(
            f_top.masked_fill(mask[:, :1] == 0, -1e4),
            f_bot.masked_fill(mask[:, 1:] == 0, -1e4))))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
