# A3 · Image and title classification

This experiment studies 101-class prediction from a food image and its English listing title. Two frozen encoders produce pooled features. Image and text probes, probability averaging, feature concatenation, and gated fusion share the fixed M1 splits. The practical use case is menu or product categorization, including listings with one missing input.

## Phase 0 quickstart

Open `notebooks/A3_M3_Colab_Run.ipynb` on a GPU runtime. Set the path to the local project checkout or its minimal ZIP export. Leave `SMOKE=True` for the first run. The notebook installs the pinned CLI environment and runs tests against the original M1 files.

From `assignment3/a3_m3/`, the equivalent CLI after installing dependencies is:

```bash
python -m pytest -q
python run_a3.py all --repo ../.. --smoke --skip-benchmark \
  --work /content/upmc --state /content/drive/MyDrive/A3_experiments --device cuda
```

Pass `--archive PATH` to use an existing original dataset ZIP. The default downloads the snapshot specified in `configs/features.yaml`. Smoke unpacks 200 deterministic rows from each split. Download and setup time depends on the runtime and network. Smoke scores and predictions come from validation only. Use `smoke_receipt.json` from the notebook for the first review.

## Subsequent stages

Run each row only after the preceding review. Use the same checkout, state folder and pinned environment throughout.

| Review stage | CLI commands | Evidence under the state folder |
|---|---|---|
| Full feature extraction | `prepare`, `extract` | `cache/full/<signature>/extract_meta.json`, manifest checksums, dimensions and timings |
| Validation selection, then locked evaluation | `train`, `evaluate`, `report` | `outputs/<run_id>/selection.json`, `evaluation_metrics.json`, `tables/results_main.csv`, `tables/results_ablation.csv`, `tables/hparam_grid.csv`, `tables/a5_pool_val.csv` |
| Detailed analysis | `analyze` | `tables/`, `figures/`, `private/error_review.csv` |

Without `--smoke`, the default seeds are 42, 43, 44. The notebook uses separate smoke/full state and writes checkpoints to `runs/<key>/best.pt` inside each output directory. A matching complete feature split or head run is reused. Failed feature splits and interrupted head runs restart individually. A completed prediction file is reused for metrics and post-hoc analyses. For a fresh runtime, run `prepare` before analysis to restore local images. Keep one writer per persistent state folder.

The training config specifies the search grid, label smoothing, auxiliary weights, exclusive modality dropout, scheduler and early stopping. A5 chooses pooling by mean validation macro-F1 across seeds, with a lexical tie-break (CLS before mean). Grid ties keep the first listed configuration. Probabilities are averaged with equal weights for late fusion. Full and clean scores come from the same stored official-test predictions. All macro-F1 computations average over the same 101 labels, including labels with zero support. Standard deviations use the sample denominator. The seed-42 significance table gives the exact two-sided McNemar test and paired percentile intervals over test samples.

## Interpreting the outputs

- `condition=image` means the image is missing. `condition=text` means the title is missing. Concatenation receives a zero feature. GMU receives the learned missing vector.
- `support_conflict.csv` uses the image and text MLPs as references. The gate column is the mean image-branch coefficient across examples and hidden features.
- The boilerplate flag uses frequencies in the training partition and the literal `#NAME?`. HTML flags use the title before unescaping.
- `private/error_review.csv` is a deterministic sample of at most 50 GMU errors. Use the image path and title to review each row. Save a copy as `private/error_review_labeled.csv`. Set `review_category` to one of `visual_confusion`, `uninformative_title`, `misleading_title`, `ambiguous_or_noisy_image`, `duplicate_related` or `other`, and add a short note. Rerun `analyze --skip-benchmark` to tally the reviewed subset. A blank category means human judgment is pending.
- `latency.csv` times in-memory encoded image bytes and raw title through CPU decoding, transforms, tokenization, host/device transfer, active encoders, head and label return. It records warm-up-excluded batch latency, per-item time, repetitions, device and CPU thread count. Disk I/O is outside this measurement. Each active encoder is counted once for late averaging.
- `compute_cost.csv` reports head parameters, checkpoint size, feature-cache footprint, extraction time per split and head training time. The training cost of reused late-fusion heads is recorded in the two unimodal rows.

## Technical references

- Dataset mirror and pinned archive: https://huggingface.co/datasets/kkim0451/UPMC-Food101
- Image encoder: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html
- Text encoder: https://huggingface.co/distilbert/distilbert-base-uncased

