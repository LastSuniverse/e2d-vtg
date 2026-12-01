from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import BoundaryDataset, collate_boundary
from .losses import BoundaryMambaLoss
from .model import BoundaryMamba
from .train import evaluate


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a Boundary-Mamba checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--video-cache", required=True)
    ap.add_argument("--query-cache", required=True)
    ap.add_argument("--video-key", choices=["qid", "vid"], default="qid")
    ap.add_argument("--video-dim", type=int, required=True)
    ap.add_argument("--text-dim", type=int, required=True)
    ap.add_argument("--model-dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--state-dim", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-video-len", type=int, default=75)
    ap.add_argument("--max-query-len", type=int, default=64)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = BoundaryDataset(args.jsonl, args.video_cache, args.query_cache, args.video_key,
                         args.max_video_len, args.max_query_len, strict=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                        collate_fn=collate_boundary)
    model = BoundaryMamba(args.video_dim, args.text_dim, args.model_dim, args.layers, args.state_dim).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state.get("model", state), strict=True)
    metrics = evaluate(model, loader, BoundaryMambaLoss(), device)
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["records"] = len(ds)
    metrics["dataset_protocol"] = "official test or TimeLens test; one ground-truth window per query"
    metrics["prediction_rank"] = 1
    metrics["standard_metrics"] = {k: metrics[k] for k in ("R1@0.3", "R1@0.5", "R1@0.7", "mIoU")}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
