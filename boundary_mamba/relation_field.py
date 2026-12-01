"""Low-rank start/end relation-field detector for temporal grounding.

Unlike set-based decoders, this model scores every valid (start, end) pair in
a triangular temporal grid. The embedding inputs stay frozen; only the
projection, temporal fusion, and relation detector are learned.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RelationFieldGrounder(nn.Module):
    def __init__(self, video_dim: int = 2048, text_dim: int = 2048,
                 dim: int = 256, rank: int = 32, max_len: int = 128,
                 heads: int = 8) -> None:
        super().__init__()
        self.video_in = nn.Sequential(nn.Linear(video_dim, dim), nn.LayerNorm(dim))
        self.text_in = nn.Sequential(nn.Linear(text_dim, dim), nn.LayerNorm(dim))
        self.position = nn.Embedding(max_len, dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.scales = nn.ModuleList([
            nn.Sequential(nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim),
                          nn.Conv1d(dim, dim, 1), nn.GELU())
            for k in (3, 7, 15)
        ])
        self.scale_gate = nn.Linear(dim, 3)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.1,
                                       activation="gelu", batch_first=True,
                                       norm_first=True), 2)
        self.start = nn.Linear(dim, rank)
        self.end = nn.Linear(dim, rank)
        self.start_aux = nn.Linear(dim, 1)
        self.end_aux = nn.Linear(dim, 1)
        self.width_bias = nn.Embedding(max_len, 1)
        self.rank_scale = rank ** -0.5

    def forward(self, video: Tensor, text: Tensor, video_mask: Tensor,
                text_mask: Tensor) -> Dict[str, Tensor]:
        b, length, _ = video.shape
        v = self.video_in(video.float())
        t = self.text_in(text.float())
        q = (t * text_mask.unsqueeze(-1)).sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
        cross, _ = self.cross(v, t, t, key_padding_mask=~text_mask)
        pos = torch.arange(length, device=video.device).clamp_max(
            self.position.num_embeddings - 1)
        base = (v + cross + self.position(pos)[None]) * video_mask.unsqueeze(-1).to(v.dtype)
        branches = torch.stack([m(base.transpose(1, 2)).transpose(1, 2)
                                for m in self.scales], dim=1)
        gate = torch.softmax(self.scale_gate(q), -1)[:, :, None, None]
        h = self.temporal(base + (branches * gate).sum(1),
                          src_key_padding_mask=~video_mask)
        h = h * video_mask.unsqueeze(-1).to(h.dtype)

        s = self.start(h)
        e = self.end(h)
        relation = torch.einsum("bir,bjr->bij", s, e) * self.rank_scale
        starts = self.start_aux(h).squeeze(-1)
        ends = self.end_aux(h).squeeze(-1)
        neg = torch.full_like(starts, -1e4)
        starts = torch.where(video_mask, starts, neg)
        ends = torch.where(video_mask, ends, neg)
        end_idx = torch.arange(length, device=video.device).view(1, 1, length)
        start_idx = torch.arange(length, device=video.device).view(1, length, 1)
        width = (end_idx - start_idx).clamp(0, self.width_bias.num_embeddings - 1)
        duration_prior = self.width_bias(width).squeeze(-1)
        logits = relation + starts.unsqueeze(-1) + ends.unsqueeze(-2) + duration_prior

        # Pair (i,j) means [i/L, (j+1)/L]; padded locations and reversed
        # intervals are excluded from both training and decoding.
        tri = torch.ones(length, length, dtype=torch.bool, device=video.device).triu(0)
        valid = video_mask[:, :, None] & video_mask[:, None, :] & tri[None]
        logits = logits.masked_fill(~valid, -1e4)
        flat = logits.flatten(1).argmax(-1)
        i = flat // length
        j = flat % length
        rows = torch.arange(b, device=video.device)
        best = torch.stack((i.float() / length, (j.float() + 1) / length), -1)
        return {"relation_logits": logits, "start_logits": starts,
                "end_logits": ends, "best_norm": best}


def relation_field_loss(out: Dict[str, Tensor], gt_norm: Tensor,
                        video_mask: Tensor, softness: float = 0.08) -> Dict[str, Tensor]:
    """IoU-distribution ranking over all valid spans plus boundary auxiliaries."""
    logits = out["relation_logits"].float()
    b, length, _ = logits.shape
    idx = torch.arange(length, device=logits.device, dtype=torch.float32)
    starts = idx / length
    ends = (idx + 1) / length
    ps = starts.view(1, length, 1)
    pe = ends.view(1, 1, length)
    gs, ge = gt_norm[:, 0, None, None], gt_norm[:, 1, None, None]
    inter = (torch.minimum(pe, ge) - torch.maximum(ps, gs)).clamp_min(0)
    union = (pe - ps).clamp_min(0) + (ge - gs).clamp_min(0) - inter
    tiou = (inter / union.clamp_min(1e-6)).clamp(0, 1)
    tri = torch.ones(length, length, dtype=torch.bool, device=logits.device).triu(0)
    valid = video_mask[:, :, None] & video_mask[:, None, :] & tri[None]
    # A temperature-scaled IoU distribution gives credit to nearby valid spans
    # while retaining a strong preference for intervals with high overlap.
    target = torch.softmax((tiou / softness).masked_fill(~valid, -1e4).flatten(1), -1)
    pair_loss = -(target * logits.flatten(1).log_softmax(-1)).sum(-1).mean()

    sigma = 1.25 / length
    ts = torch.softmax(-0.5 * ((starts[None] - gt_norm[:, :1]) / sigma) ** 2, -1)
    te = torch.softmax(-0.5 * ((ends[None] - gt_norm[:, 1:]) / sigma) ** 2, -1)
    ts = ts * video_mask; te = te * video_mask
    ts = ts / ts.sum(-1, keepdim=True).clamp_min(1e-6)
    te = te / te.sum(-1, keepdim=True).clamp_min(1e-6)
    start_loss = -(ts * out["start_logits"].float().log_softmax(-1)).sum(-1).mean()
    end_loss = -(te * out["end_logits"].float().log_softmax(-1)).sum(-1).mean()
    total = pair_loss + 0.25 * (start_loss + end_loss)
    return {"loss": total, "pair": pair_loss,
            "start": start_loss, "end": end_loss}

