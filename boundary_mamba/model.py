from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        scale = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * scale).to(dtype=x.dtype) * self.weight


class SelectiveSSMCore(nn.Module):
    """A dependency-free selective state-space core.

    The recurrence follows the Mamba family design: input-dependent delta, B
    and C parameters, diagonal negative state dynamics, and a gated output.
    It is deliberately small because temporal grounding sequences are short
    (usually <= 75 tokens).  This avoids compiling mamba-ssm on every host
    while keeping the model's temporal inductive bias explicit.
    """

    def __init__(
        self,
        dim: int,
        inner_dim: int,
        state_dim: int = 16,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.inner_dim = inner_dim
        self.state_dim = state_dim
        self.in_proj = nn.Linear(dim, inner_dim * 2)
        self.local_conv = nn.Conv1d(
            inner_dim,
            inner_dim,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=inner_dim,
        )
        self.dt_proj = nn.Linear(inner_dim, inner_dim)
        self.b_proj = nn.Linear(inner_dim, inner_dim * state_dim)
        self.c_proj = nn.Linear(inner_dim, inner_dim * state_dim)
        self.out_proj = nn.Linear(inner_dim, dim)
        # A is negative and log-parameterized for stable long-range decay.
        base = torch.arange(1, state_dim + 1, dtype=torch.float32)
        self.a_log = nn.Parameter(torch.log(base).repeat(inner_dim, 1))
        self.dt_bias = nn.Parameter(torch.zeros(inner_dim))
        self.norm = RMSNorm(dim)
        self.dropout = nn.Dropout(0.1)

    def _scan(self, u: Tensor, dt: Tensor, b: Tensor, c: Tensor) -> Tensor:
        # u/dt: [B,T,H], b/c: [B,T,H,N]
        # Keep the recurrent state in fp32 under AMP.  This is important for
        # long products of exp(delta*A), especially on consumer GPUs.
        u32, dt32, b32, c32 = u.float(), dt.float(), b.float(), c.float()
        batch, steps, hidden = u32.shape
        state = u32.new_zeros(batch, hidden, self.state_dim)
        a = -torch.exp(self.a_log.float()).to(device=u.device)
        outputs = []
        for t in range(steps):
            d_t = dt32[:, t].unsqueeze(-1)
            state = torch.exp(d_t * a.unsqueeze(0)) * state
            state = state + d_t * b32[:, t] * u32[:, t].unsqueeze(-1)
            outputs.append((state * c32[:, t]).sum(-1))
        return torch.stack(outputs, dim=1).to(dtype=u.dtype)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = self.local_conv(u.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        u = F.silu(u)
        dt = F.softplus(self.dt_proj(u) + self.dt_bias).clamp(max=1.0)
        b = self.b_proj(u).view(x.shape[0], x.shape[1], self.inner_dim, self.state_dim)
        c = self.c_proj(u).view(x.shape[0], x.shape[1], self.inner_dim, self.state_dim)
        y = self._scan(u, dt, b, c)
        y = y * F.silu(gate)
        return residual + self.dropout(self.out_proj(y))


class BiMamba2LiteBlock(nn.Module):
    """Bidirectional temporal Mamba-style block with residual pre-norm."""

    def __init__(self, dim: int, expand: int = 2, state_dim: int = 16) -> None:
        super().__init__()
        inner = dim * expand
        self.forward_core = SelectiveSSMCore(dim, inner, state_dim=state_dim)
        self.backward_core = SelectiveSSMCore(dim, inner, state_dim=state_dim)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 4, dim),
            nn.Dropout(0.1),
        )

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        # Keep padding inert before and after the recurrent passes.
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        fwd = self.forward_core(x)
        bwd = torch.flip(self.backward_core(torch.flip(x, dims=[1])), dims=[1])
        x = 0.5 * (fwd + bwd)
        x = x + self.ffn(self.ffn_norm(x))
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class TemporalFPN(nn.Module):
    """Three-scale temporal pyramid that preserves the original resolution."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.l0 = nn.Conv1d(dim, dim, 3, padding=1)
        self.l1 = nn.Conv1d(dim, dim, 3, padding=1)
        self.l2 = nn.Conv1d(dim, dim, 3, padding=1)
        self.fuse = nn.Sequential(nn.LayerNorm(dim * 3), nn.Linear(dim * 3, dim), nn.GELU())

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        t = x.shape[1]
        if mask is not None:
            # Padding is zeroed by the recurrent blocks, but ordinary average
            # pooling would still dilute a valid window near the sequence end.
            # Pool numerator and occupancy separately so each scale remains
            # invariant to the amount of right padding in a batch.
            m = mask.to(dtype=x.dtype).unsqueeze(1)
            x_ch = x.transpose(1, 2) * m
            p0 = F.gelu(self.l0(x_ch)).transpose(1, 2)
            p1 = F.avg_pool1d(x_ch, 2, stride=2, ceil_mode=True)
            d1 = F.avg_pool1d(m, 2, stride=2, ceil_mode=True)
            p1 = p1 / d1.clamp_min(1e-6)
            p2 = F.avg_pool1d(x_ch, 4, stride=4, ceil_mode=True)
            d2 = F.avg_pool1d(m, 4, stride=4, ceil_mode=True)
            p2 = p2 / d2.clamp_min(1e-6)
        else:
            p0 = F.gelu(self.l0(x.transpose(1, 2))).transpose(1, 2)
            p1 = F.avg_pool1d(x.transpose(1, 2), 2, stride=2, ceil_mode=True)
            p2 = F.avg_pool1d(x.transpose(1, 2), 4, stride=4, ceil_mode=True)
        p1 = F.gelu(self.l1(p1)).transpose(1, 2)
        p1 = F.interpolate(p1.transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
        p2 = F.gelu(self.l2(p2)).transpose(1, 2)
        p2 = F.interpolate(p2.transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
        out = self.fuse(torch.cat([p0, p1, p2], dim=-1))
        return out if mask is None else out * mask.unsqueeze(-1).to(out.dtype)


class BoundaryMamba(nn.Module):
    """Dense boundary-field temporal grounding model.

    The model predicts start/end distributions and a triangular start-end
    quality field.  It intentionally has no object queries, SlotAttention,
    DAB reference points, or Hungarian matching.
    """

    def __init__(
        self,
        video_dim: int,
        text_dim: int,
        model_dim: int = 256,
        layers: int = 3,
        state_dim: int = 16,
        heads: int = 8,
    ) -> None:
        super().__init__()
        self.video_in = nn.Sequential(nn.Linear(video_dim, model_dim), nn.LayerNorm(model_dim))
        self.text_in = nn.Sequential(nn.Linear(text_dim, model_dim), nn.LayerNorm(model_dim))
        self.cross = nn.MultiheadAttention(model_dim, heads, dropout=0.1, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(model_dim, model_dim * 2), nn.GELU(), nn.Linear(model_dim * 2, model_dim * 2))
        self.temporal = nn.ModuleList([BiMamba2LiteBlock(model_dim, state_dim=state_dim) for _ in range(layers)])
        self.fpn = TemporalFPN(model_dim)
        self.out_norm = RMSNorm(model_dim)
        self.start_head = nn.Sequential(nn.Linear(model_dim, model_dim), nn.GELU(), nn.Linear(model_dim, 1))
        self.end_head = nn.Sequential(nn.Linear(model_dim, model_dim), nn.GELU(), nn.Linear(model_dim, 1))
        self.start_emb = nn.Linear(model_dim, model_dim // 2)
        self.end_emb = nn.Linear(model_dim, model_dim // 2)
        self.pair_proj = nn.Linear(model_dim, model_dim)
        self.quality_head = nn.Sequential(
            nn.Linear(model_dim * 5, model_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(model_dim, 1)
        )

    @staticmethod
    def _masked_mean(x: Tensor, mask: Optional[Tensor]) -> Tensor:
        if mask is None:
            return x.mean(1)
        w = mask.to(x.dtype).unsqueeze(-1)
        return (x * w).sum(1) / w.sum(1).clamp_min(1.0)

    def forward(
        self,
        video: Tensor,
        text: Tensor,
        video_mask: Optional[Tensor] = None,
        text_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        x = self.video_in(video)
        q = self.text_in(text)
        if video_mask is None:
            video_mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if text_mask is None:
            text_mask = torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)
        qctx, _ = self.cross(x, q, q, key_padding_mask=~text_mask)
        qsum = self._masked_mean(q, text_mask)
        scale, shift = self.gate(qsum).chunk(2, dim=-1)
        x = x + qctx + x * torch.tanh(scale).unsqueeze(1) + shift.unsqueeze(1)
        for layer in self.temporal:
            x = layer(x, video_mask)
        x = self.out_norm(self.fpn(x, video_mask))

        start_logits = self.start_head(x).squeeze(-1)
        end_logits = self.end_head(x).squeeze(-1)
        s = self.start_emb(x)
        e = self.end_emb(x)
        pair_logits = torch.einsum("bsh,beh->bse", s, e) / math.sqrt(s.shape[-1])
        # Pair representation: start, end, absolute difference, product, text.
        xs = x.unsqueeze(2)
        xe = x.unsqueeze(1)
        pair = torch.cat([xs.expand(-1, -1, x.shape[1], -1), xe.expand(-1, x.shape[1], -1, -1),
                          (xs - xe).abs(), xs * xe,
                          qsum[:, None, None, :].expand(-1, x.shape[1], x.shape[1], -1)], dim=-1)
        quality_logits = self.quality_head(pair).squeeze(-1)
        # A temporal segment must have positive duration; exclude the diagonal
        # so degenerate start=end proposals cannot win the top-1 metric.
        tri = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), diagonal=1)
        valid = video_mask[:, :, None] & video_mask[:, None, :] & tri[None]
        invalid = ~valid
        pair_logits = pair_logits.masked_fill(invalid, -1e4)
        quality_logits = quality_logits.masked_fill(invalid, -1e4)
        start_logits = start_logits.masked_fill(~video_mask, -1e4)
        end_logits = end_logits.masked_fill(~video_mask, -1e4)
        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "span_logits": pair_logits,
            "quality_logits": quality_logits,
            "video_mask": video_mask,
        }
