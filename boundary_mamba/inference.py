from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor


def temporal_nms(spans: Tensor, scores: Tensor, threshold: float = 0.7, topk: int = 10) -> Tensor:
    order = scores.argsort(descending=True)
    keep: List[int] = []
    while order.numel() and len(keep) < topk:
        i = int(order[0])
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        inter = (torch.minimum(spans[i, 1], spans[rest, 1]) - torch.maximum(spans[i, 0], spans[rest, 0])).clamp_min(0)
        union = (spans[i, 1] - spans[i, 0]).clamp_min(1e-6) + (spans[rest, 1] - spans[rest, 0]).clamp_min(1e-6) - inter
        iou = inter / union.clamp_min(1e-6)
        order = rest[iou <= threshold]
    return torch.tensor(keep, device=spans.device, dtype=torch.long)


@torch.no_grad()
def decode_topk(outputs: Dict[str, Tensor], durations: Tensor, topk: int = 10, nms: float = 0.7) -> List[Dict[str, Tensor]]:
    span_logits = outputs["span_logits"]
    quality = outputs["quality_logits"].sigmoid()
    start = outputs["start_logits"].sigmoid()
    end = outputs["end_logits"].sigmoid()
    valid = outputs["video_mask"]
    b, t, _ = span_logits.shape
    result = []
    for i in range(b):
        tri = torch.triu(torch.ones(t, t, dtype=torch.bool, device=span_logits.device), diagonal=1)
        m = tri & valid[i, :, None] & valid[i, None, :]
        score = span_logits[i].sigmoid() * quality[i] * start[i, :, None] * end[i, None, :]
        score = score.masked_fill(~m, -1)
        flat = score.flatten()
        k = min(max(topk * 8, topk), int(m.sum().item()))
        vals, inds = torch.topk(flat, k=k)
        # Each feature token represents a cell [i/t, (i+1)/t]. This matches
        # UVCOM's clip-index conversion and avoids shrinking all intervals at
        # the final boundary.
        s = torch.div(inds, t, rounding_mode="floor").float() / max(t, 1)
        e = ((inds % t).float() + 1.0) / max(t, 1)
        spans = torch.stack([s, e], dim=-1)
        keep = temporal_nms(spans, vals, threshold=nms, topk=topk)
        spans = spans[keep] * durations[i]
        result.append({"spans": spans, "scores": vals[keep]})
    return result


def span_iou(a: Tensor, b: Tensor) -> Tensor:
    inter = (torch.minimum(a[..., 1], b[..., 1]) - torch.maximum(a[..., 0], b[..., 0])).clamp_min(0)
    union = (a[..., 1] - a[..., 0]).clamp_min(1e-6) + (b[..., 1] - b[..., 0]).clamp_min(1e-6) - inter
    return inter / union.clamp_min(1e-6)
