# A3 · Image and title classification

16-slide speaking outline. The time budget is 11 minutes. Speaker A covers slides 1–8 (5:30), Speaker B covers slides 9–16 (5:30). Use the files from the full run selected for the report. Replace all draft markers before recording.

### 1 · When a menu photo and its title disagree — A · 0:00–0:40

- Predict one of 101 dish categories for one image–title pair.
- Ask when the second modality changes a correct or incorrect decision.
- Use a real pair to introduce the question and reveal its label after the audience sees both inputs.

Visual: one inspected pair from `sample_pairs_preview.png`.

### 2 · What a single prediction represents — A · 0:40–1:20

- One image and one English recipe-page title share a category.
- The project audit records 86,768 usable pairs and zero missing inputs.
- Merchant listing classification provides a use case; merchant-domain performance remains unmeasured.

Visual: crop one row from `sample_pairs_preview.png` and label the two inputs.

### 3 · Titles often reveal the category — A · 1:20–2:00

- A verbatim class-name substring appears in 72.08% of audited titles.
- Median title length is seven words. The typed error string `#NAME?` occurs 235 times.
- Compare examples with and without the label cue in the later subgroup analysis.

Visual: `text_length_distribution.png` and `modality_quality_summary.png`.

### 4 · The clean test removes cross-partition image matches — A · 2:00–2:45

- Original training and validation have 52,068 and 13,017 pairs.
- Preserve all 21,683 official-test pairs for the full score.
- Excluding the union of exact and candidate near-matches leaves 18,971 pairs. The matching sets overlap.

Visual: `near_duplicate_preview.png` plus a two-row full/clean table.

### 5 · Feature extraction is shared — A · 2:45–3:25

- Frozen ConvNeXt-Tiny produces a 768-dimensional image feature.
- Frozen DistilBERT provides CLS and masked-mean representations.
- Preserve row identity when caching. The official partition accompanies the image ID.

Visual: pipeline from `report_part1_part2.tex`.

### 6 · Four comparisons separate single inputs from learned fusion — A · 3:25–4:05

- Image MLP and text MLP establish two independent reference points.
- Concatenation trains one head on the two normalized vectors.
- GMU computes a gate per hidden feature. Equal-probability averaging supplies a second simple baseline.

Visual: model table in `report_part1_part2.tex`.

### 7 · How the gate handles an absent input — A · 4:05–4:50

- The gate mixes projected image and text features before classification.
- Each modality has a 0.15 probability of being masked during GMU training; the two events are exclusive.
- Auxiliary classifiers supervise each projected branch. The mean gate summarizes the mixing coefficients.

Visual: GMU equations from `report_part1_part2.tex`.

### 8 · Choose on validation, then lock the checkpoints — A · 4:50–5:30

- Compare pooling over three seeds. Search learning rate and dropout at seed 42 for the two learned fusion heads.
- Select checkpoints by validation macro-F1 and retain the full configuration.
- State the chosen settings: ⟪TBD: pooling and two head configs — nguồn: selection.json⟫.

Visual: `hparam_grid.csv` and `validation_curves.png`.

### 9 · Does fusion improve on the strongest single input? — B · 5:30–6:20

- Identify the best fusion and unimodal head on validation.
- Report paired-input macro-F1 on validation, official test and clean test with seed dispersion.
- Give the full-test difference and its seed-42 paired interval: ⟪TBD: difference and interval — nguồn: results_main.csv + significance.csv⟫.

Visual: compact results table derived from `results_main.csv`.

### 10 · Which modification accounts for a change? — B · 6:20–7:00

- Compare the complete GMU with each of no dropout, no auxiliary loss, and no gate.
- Show the CLS versus masked-mean comparison on validation separately.
- Describe the extent to which the seed-level results agree: ⟪TBD: comparison and spread — nguồn: metrics_by_seed.csv + a5_pool_val.csv⟫.

Visual: `results_ablation.csv` and `a5_pool_val.csv`.

### 11 · The cost of losing a modality — B · 7:00–7:40

- Compare the same checkpoint with paired input, image absent and title absent.
- Report the drop in macro-F1 in percentage points for each missing input.
- State which model remains stronger under each condition: ⟪TBD: paired-minus-missing deltas — nguồn: metrics_by_seed.csv⟫.

Visual: two-model table from `results_ablation.csv` and `results_main.csv`.

### 12 · When only one branch is right — B · 7:40–8:25

- Show the four groups defined by the two unimodal MLPs and their sample shares.
- Compare GMU and concatenation when image alone is right and when title alone is right.
- Give one strong-conflict result alongside its denominator: ⟪TBD: follow choice and accuracy — nguồn: strong_conflict.csv⟫.

Visual: `support_conflict.csv` with `conflict_corrected.png`.

### 13 · What the errors look like — B · 8:25–9:05

- Show one directed class confusion with its count and the reverse count if available.
- Inspect a failed pair with its title and reference label.
- Report only completed human review: ⟪TBD: reviewed denominator and category share — nguồn: human_error_frequency.csv⟫.

Visual: `confusion.png`, `gmu_errors.png`, and one reviewed row.

### 14 · Accuracy and inference cost — B · 9:05–9:45

- Distinguish one-time feature extraction from serving a new listing.
- Show CPU/GPU batch-1 latency and GPU batch-64 latency with explicit units.
- Identify the measured trade-off: ⟪TBD: macro-F1, latency and parameter count — nguồn: results_main.csv + latency.csv + compute_cost.csv⟫.

Visual: `f1_latency_params.png` and one latency row.

### 15 · Replay the same listing — B · 9:45–10:25

- Use a dish image and title cleared for display.
- Show top five predictions, then hide the title and repeat with the image hidden.
- Read the gate as an average coefficient. Capture the actual output once the trained demo loads.

Visual: `demo_screenshot.png`, to be captured locally from the verified checkpoint.

### 16 · Answer the research question — B · 10:25–11:00

- Give the comparison, effect size and split: ⟪TBD: main conclusion — nguồn: results_main.csv⟫.
- Name one failure condition and the corresponding number of examples.
- Identify one follow-up suggested by that failure, such as token-level fusion or merchant-domain evaluation.

Visual: one result row plus one verified counterexample from `gmu_errors.png`.
