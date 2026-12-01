"""Re-score UVCOM/MOD6 predictions using the shared top-1 VTG metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .unified_metrics import standard_vtg_metrics


def read_jsonl(path: str):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--ground-truth", required=True)
    a = p.parse_args()
    pred, gt = read_jsonl(a.predictions), read_jsonl(a.ground_truth)
    pred_qids = {int(x["qid"]) for x in pred}
    gt_qids = {int(x["qid"]) for x in gt}
    if pred_qids != gt_qids:
        raise RuntimeError(f"qid mismatch: predictions={len(pred_qids)} test={len(gt_qids)}")
    if len(gt_qids) != 3720:
        raise RuntimeError(f"Expected 3,720 official Charades-STA test qids, got {len(gt_qids)}")
    result = {k: round(v * 100, 4)
              for k, v in standard_vtg_metrics(pred, gt).items()}
    print(json.dumps({"n": len(gt_qids), "top1_percent": result}, sort_keys=True))


if __name__ == "__main__":
    main()
