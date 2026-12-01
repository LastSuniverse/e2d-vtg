from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import BoundaryDataset, collate_boundary
from .inference import decode_topk, span_iou
from .losses import BoundaryMambaLoss
from .model import BoundaryMamba


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: Dict, device: torch.device) -> Dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: BoundaryMambaLoss, device: torch.device) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = {}
    n = 0
    r03 = r05 = r07 = miou = 0.0
    r5_03 = r5_05 = r5_07 = 0.0
    r10_03 = r10_05 = r10_07 = 0.0
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["video"], batch["text"], batch["video_mask"], batch["text_mask"])
        losses = criterion(out, batch)
        bs = batch["video"].shape[0]
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v) * bs
        decoded = decode_topk(out, batch["durations"], topk=10)
        gt = batch["gt_seconds"]
        for i, d in enumerate(decoded):
            ious = span_iou(d["spans"], gt[i].unsqueeze(0)).reshape(-1)
            if not ious.numel():
                top1 = top5 = top10 = 0.0
            else:
                top1 = float(ious[0].item())
                top5 = float(ious[:5].max().item())
                top10 = float(ious[:10].max().item())
            # R@1 is deliberately computed from the first ranked proposal.
            # The older implementation used max(IoU over top-10) while naming
            # it R1, which made comparisons with UVCOM/MOD6 invalid.
            r03 += top1 >= 0.3
            r05 += top1 >= 0.5
            r07 += top1 >= 0.7
            r5_03 += top5 >= 0.3
            r5_05 += top5 >= 0.5
            r5_07 += top5 >= 0.7
            r10_03 += top10 >= 0.3
            r10_05 += top10 >= 0.5
            r10_07 += top10 >= 0.7
            miou += top1
        n += bs
    n = max(n, 1)
    result = {k: v / n for k, v in sums.items()}
    result.update({
        "R1@0.3": r03 / n, "R1@0.5": r05 / n, "R1@0.7": r07 / n,
        "R5@0.3": r5_03 / n, "R5@0.5": r5_05 / n, "R5@0.7": r5_07 / n,
        "R10@0.3": r10_03 / n, "R10@0.5": r10_05 / n, "R10@0.7": r10_07 / n,
        "mIoU": miou / n,
        "metric_protocol": "Charades-STA official test; top-1 R1@0.3/R1@0.5/R1@0.7/mIoU",
    })
    return result


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler, epoch: int, metrics: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "epoch": epoch, "metrics": metrics}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Boundary-Mamba on cached temporal features")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--train-video-cache", required=True)
    ap.add_argument("--eval-video-cache", required=True)
    ap.add_argument("--train-query-cache", required=True)
    ap.add_argument("--eval-query-cache", required=True)
    ap.add_argument("--video-key", choices=["qid", "vid"], default="qid")
    ap.add_argument("--video-dim", type=int, required=True)
    ap.add_argument("--text-dim", type=int, required=True)
    ap.add_argument("--model-dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--state-dim", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=2018)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-video-len", type=int, default=75)
    ap.add_argument("--max-query-len", type=int, default=64)
    ap.add_argument("--clip-len", type=float, default=1.0,
                    help="Seconds per cached temporal feature; matches UVCOM clip_length")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", default=None, help="Resume model/optimizer/scheduler from a saved checkpoint")
    args = ap.parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strict = not args.allow_missing
    train_ds = BoundaryDataset(args.train_jsonl, args.train_video_cache, args.train_query_cache, args.video_key,
                               args.max_video_len, args.max_query_len, strict=strict,
                               clip_len=args.clip_len)
    eval_ds = BoundaryDataset(args.eval_jsonl, args.eval_video_cache, args.eval_query_cache, args.video_key,
                              args.max_video_len, args.max_query_len, strict=strict,
                              clip_len=args.clip_len)
    print(f"train={len(train_ds)} eval={len(eval_ds)} missing_train(video={train_ds.missing_video},query={train_ds.missing_query})", flush=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda", persistent_workers=args.workers > 0, collate_fn=collate_boundary)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                             pin_memory=device.type == "cuda", persistent_workers=args.workers > 0, collate_fn=collate_boundary)
    model = BoundaryMamba(args.video_dim, args.text_dim, args.model_dim, args.layers, args.state_dim).to(device)
    criterion = BoundaryMambaLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    start_epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        metrics_path = out / "metrics.jsonl"
        if metrics_path.exists():
            previous = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            if previous:
                best = max(float(row["R1@0.5"]) for row in previous)
        else:
            best = float(state.get("metrics", {}).get("R1@0.5", -1.0))
        print(f"resumed checkpoint epoch={state['epoch']} next_epoch={start_epoch} best_R1@0.5={best:.4f}", flush=True)
    global_step = 0
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                outputs = model(batch["video"], batch["text"], batch["video_mask"], batch["text_mask"])
                losses = criterion(outputs, batch)
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # A scaler can skip an optimizer step after detecting overflow;
            # keep the scheduler aligned with actual parameter updates.
            if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                scheduler.step()
            running += float(losses["loss"].detach())
            global_step += 1
            if global_step % 100 == 0:
                print(f"epoch={epoch} step={global_step} train_loss={running / 100:.4f} lr={scheduler.get_last_lr()[0]:.3g}", flush=True)
                running = 0.0
            if args.max_steps and global_step >= args.max_steps:
                break
        metrics = evaluate(model, eval_loader, criterion, device)
        metrics["epoch"] = epoch
        metrics["input_protocol"] = "pooler_output; L2 normalize video/text; append two-dim TEF"
        metrics["label_timebase"] = "ctx_l * clip_len; UVCOM-compatible"
        metrics["split_protocol"] = "Charades-STA official full train; official test every epoch"
        metrics["lr"] = scheduler.get_last_lr()[0]
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        save_checkpoint(out / "last.ckpt", model, optimizer, scheduler, epoch, metrics)
        if metrics["R1@0.5"] > best:
            best = metrics["R1@0.5"]
            save_checkpoint(out / "model_best.ckpt", model, optimizer, scheduler, epoch, metrics)
        if args.max_steps and global_step >= args.max_steps:
            break
    (out / "metrics.json").write_text(json.dumps({"best_R1@0.5": best}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
