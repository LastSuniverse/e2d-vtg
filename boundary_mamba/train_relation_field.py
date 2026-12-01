"""Train and validate the low-rank 2-D temporal relation-field detector."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BoundaryDataset, collate_boundary
from .relation_field import RelationFieldGrounder, relation_field_loss
from .inference import span_iou


def metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
    iou = span_iou(pred, gt).reshape(-1)
    return {"R1@0.3": float((iou >= .3).float().mean()),
            "R1@0.5": float((iou >= .5).float().mean()),
            "R1@0.7": float((iou >= .7).float().mean()),
            "mIoU": float(iou.mean())}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        out = model(batch["video"], batch["text"], batch["video_mask"], batch["text_mask"])
        pred = out["best_norm"] * batch["durations"][:, None]
        gt = batch["gt_seconds"]
        preds.append(pred.float().cpu()); gts.append(gt.float().cpu())
    return metrics(torch.cat(preds), torch.cat(gts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--val-jsonl", required=True)
    p.add_argument("--train-video-cache", required=True)
    p.add_argument("--eval-video-cache", required=True)
    p.add_argument("--train-query-cache", required=True)
    p.add_argument("--eval-query-cache", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--video-dim", type=int, default=2050)
    p.add_argument("--text-dim", type=int, default=2048)
    p.add_argument("--clip-len", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=2020)
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = BoundaryDataset(a.train_jsonl, a.train_video_cache, a.train_query_cache, "qid", clip_len=a.clip_len)
    va = BoundaryDataset(a.val_jsonl, a.eval_video_cache, a.eval_query_cache, "qid", clip_len=a.clip_len)
    if len(tr) != 12404 or len(va) != 3720:
        raise RuntimeError(f"Expected full official Charades-STA train/test (12404/3720), got {len(tr)}/{len(va)}")
    print(f"device={device} train={len(tr)} official_test={len(va)} "
          f"missing_train(video={tr.missing_video},query={tr.missing_query}) "
          f"missing_test(video={va.missing_video},query={va.missing_query})", flush=True)
    kwargs = dict(batch_size=a.batch_size, num_workers=a.workers,
                  pin_memory=device.type == "cuda", persistent_workers=a.workers > 0,
                  collate_fn=collate_boundary)
    tl = DataLoader(tr, shuffle=True, **kwargs)
    vl = DataLoader(va, shuffle=False, **kwargs)
    model = RelationFieldGrounder(a.video_dim, a.text_dim, a.dim, a.rank).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    total_steps = max(1, a.epochs * len(tl))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps, eta_min=a.lr * .05)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for ep in range(1, a.epochs + 1):
        model.train(); loss_sum = 0.; t0 = time.time()
        for batch in tl:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            # BoundaryDataset already normalizes annotation seconds by duration.
            gt = batch["spans"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                pred = model(batch["video"], batch["text"], batch["video_mask"], batch["text_mask"])
                parts = relation_field_loss(pred, gt, batch["video_mask"])
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); sched.step(); loss_sum += float(parts["loss"].detach())
        val = evaluate(model, vl, device)
        row = {"epoch": ep, "train_loss": loss_sum / max(1, len(tl)),
               **val, "lr": sched.get_last_lr()[0], "seconds": time.time() - t0,
               "input_protocol": "pooler_output; L2 normalize video/text; append two-dim TEF",
               "label_timebase": "ctx_l * clip_len; UVCOM-compatible"}
        print(json.dumps(row), flush=True)
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": sched.state_dict(), "epoch": ep, "metrics": row,
                 "config": vars(a)}
        torch.save(state, out / "last.ckpt")
        with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if val["R1@0.5"] > best:
            best = val["R1@0.5"]
            torch.save(state, out / "model_best.ckpt")


if __name__ == "__main__":
    main()
