# Boundary-Mamba

Boundary-Mamba is an independent dense temporal grounding model. It consumes
cached video/text embeddings and predicts start/end distributions plus a
triangular start-end quality field. It does not use UVCOM's slots,
SlotAttention, DAB-DETR, or Hungarian matching.

The recurrent block is a small dependency-free selective state-space model in
the Mamba family. This keeps the experiment reproducible on the AutoDL image;
it avoids requiring a custom `mamba_ssm` CUDA build. The block uses input
dependent delta/B/C parameters, diagonal negative state dynamics, and a gated
residual path.

Example Qwen run after the feature marker exists:

```bash
python -m boundary_mamba.train \
  --train-jsonl data/uvcom_jsonl/charades_sta/charades_sta_train_tvr_format.jsonl \
  --eval-jsonl data/uvcom_jsonl/charades_sta/charades_sta_test_tvr_format.jsonl \
  --train-video-cache cache/uvcom_joint/charades_sta/train/video \
  --eval-video-cache cache/uvcom_joint/charades_sta/test/video \
  --train-query-cache cache/uvcom/charades_sta/train/query \
  --eval-query-cache cache/uvcom/charades_sta/test/query \
  --video-key qid --video-dim 2048 --text-dim 2048 \
  --output-dir results_boundary_mamba/qwen --batch-size 16 --amp
```

For evaluation, point `--video-cache` and `--query-cache` at the corresponding
test caches. Training always uses the official train split; TimeLens remains a
separate test-only evaluation.

## Retrieval + Refinement

`retrieval_refine.py` and `train_retrieval_refine.py` implement a two-stage
interval detector: query-conditioned multiscale temporal features score the
full triangular start/end grid, then the top proposals receive local boundary
offsets and an IoU-quality score. It has no learned object slots, DAB decoder,
or Hungarian matching. Training uses GT-centered jitter proposals alongside
the current retrieval top-K so the refiner receives early positive examples;
inference uses only retrieved proposals. The trainer rejects any dataset sizes
other than the complete official Charades-STA train/test manifests, evaluates
the official test at every epoch, and writes unified top-1 `R1@0.3`,
`R1@0.5`, `R1@0.7`, and `mIoU` plus retrieval proposal recall.

`eval_uvcom_top1.py` applies the same four metrics to UVCOM/MOD6 prediction
JSONL files and asserts the exact official 3,720 test qids, so comparisons do
not mix UVCOM's native MR/mAP metrics with the top-1 interval metrics.
