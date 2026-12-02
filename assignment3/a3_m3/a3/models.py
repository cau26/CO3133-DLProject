"""Unimodal probes, concatenation and gated fusion on paired features."""

import torch
from torch import nn

MAIN = ("img_linear", "img_mlp", "txt_linear", "txt_mlp", "concat_mlp", "gmu")
ABLATIONS = ("gmu_no_drop", "gmu_no_aux", "gmu_no_gate")
FUSIONS = ("late_avg", "concat_mlp", "gmu")


def modality_masks(n, p, device):
    if not 0 <= p <= 0.5:
        raise ValueError("Exclusive dropout requires p in [0, 0.5]")
    draw = torch.rand(n, 1, device=device)
    return draw < p, (draw >= p) & (draw < 2 * p)


class Head(nn.Module):
    def __init__(self, kind, dim=768, hidden=512, classes=101, dropout=0.3, modality_dropout=0.15):
        super().__init__()
        self.kind = kind
        self.p = 0.0 if kind == "gmu_no_drop" else modality_dropout
        if kind.startswith("gmu"):
            self.v_proj = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.t_proj = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.missing_v = nn.Parameter(torch.zeros(1, dim))
            self.missing_t = nn.Parameter(torch.zeros(1, dim))
            if kind != "gmu_no_gate":
                self.gate = nn.Linear(2 * hidden, hidden)
            self.head = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, classes),
            )
            self.aux_v = nn.Linear(hidden, classes)
            self.aux_t = nn.Linear(hidden, classes)
        elif kind in MAIN:
            if kind == "concat_mlp":
                self.norm_v, self.norm_t = nn.LayerNorm(dim), nn.LayerNorm(dim)
                width = 2 * dim
            else:
                width = dim
            if kind.endswith("linear"):
                self.head = nn.Linear(width, classes)
            else:
                layers = [] if kind == "concat_mlp" else [nn.LayerNorm(dim)]
                self.head = nn.Sequential(
                    *layers,
                    nn.Linear(width, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, classes),
                )
        else:
            raise ValueError(f"Unknown head {kind}")

    def forward(self, v, t, missing=None):
        if missing not in (None, "image", "text"):
            raise ValueError("missing must be image, text or None")
        v, t = v.float(), t.float()
        if self.kind.startswith("gmu"):
            if self.training and missing is None and self.p:
                mv, mt = modality_masks(len(v), self.p, v.device)
                v, t = torch.where(mv, self.missing_v, v), torch.where(mt, self.missing_t, t)
            if missing == "image":
                v = self.missing_v.expand_as(v)
            if missing == "text":
                t = self.missing_t.expand_as(t)
            hv, ht = self.v_proj(v), self.t_proj(t)
            z = None
            if self.kind == "gmu_no_gate":
                h = hv + ht
            else:
                z = self.gate(torch.cat((hv, ht), 1)).sigmoid()
                h = z * hv + (1 - z) * ht
            return self.head(h), self.aux_v(hv), self.aux_t(ht), z
        if missing == "image":
            v = torch.zeros_like(v)
        if missing == "text":
            t = torch.zeros_like(t)
        if self.kind == "concat_mlp":
            x = torch.cat((self.norm_v(v), self.norm_t(t)), 1)
        else:
            x = v if self.kind.startswith("img") else t
        return self.head(x), None, None, None
