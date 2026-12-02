# Assignment 3 - M2 Draft: Unimodal and Simple-Fusion Baselines

**Multimodal image–title classification on UPMC Food-101**

**University:** Ho Chi Minh City University of Technology, VNU-HCM  
**Faculty:** Faculty of Computer Science and Engineering  
**Course:** Deep Learning and Its Applications - CO3133, Semester 261  
**Instructor:** Lê Thành Sách  
**Group:** G-M10

| Member | Student ID | Role |
|---|---|---|
| Trần Gia Lâm | 2352670 | Leader |
| Nguyễn Hữu Cầu | 2352129 | Member |

**Draft PDF:** [G-M10_A3_Draft.pdf](G-M10_A3_Draft.pdf) · **Proposal (M1):** [assignment3.md](../a3_m1/assignment3.md) · **Code:** [`assignment3/a3_m3/`](../a3_m3/)

> **Submission note.** The M2 deadline was 25 Nov 2026. These results were produced on 2 Dec 2026 and are submitted late. All numbers below come from the locked full run `full-a3b7e3cf4f4b94691e93` at commit `4ad9d5f`; the raw tables are in [`results/`](results/).

## 1. Task

Each sample is one recipe-page photo and its English title; the label is one of 101 dish categories. M2 asks whether an image-only model, a title-only model and a simple fusion of the two already separate the classes, and by how much fusion beats the stronger single modality.

## 2. Data and split (from M1, unchanged)

- 86,768 valid image–title pairs: 65,085 official train, 21,683 official test; 0 corrupt images, 0 empty titles.
- Train 52,068 / validation 13,017, split from official train with `StratifiedGroupKFold` grouped by exact (SHA-256) and near-duplicate (dHash ≤ 3) clusters; 0 train–validation overlap.
- **Clean test:** official-test images with an exact or near-duplicate match in official train (train + validation) are removed, leaving **18,971 / 21,683** samples (2,712 removed: 1,161 exact, 2,498 near-duplicate, 947 in both).
- Split CSV SHA-256 values match M1 (`train 0a7e618b…`, `val 7b5dceb0…`, `test 9d08deed…`).

## 3. Models

All heads are trained on **frozen, cached features**: ConvNeXt-Tiny (ImageNet-1K) pooled image features and DistilBERT (`distilbert-base-uncased`) title features, 768-d each.

| ID | Handbook role | Architecture |
|---|---|---|
| `img_mlp` | **Unimodal A** (image) | LayerNorm → Linear(768,512) → GELU → Dropout → Linear(512,101) |
| `txt_mlp` | **Unimodal B** (title) | same head on the title feature |
| `concat_mlp` | **Simple fusion** (intermediate) | [LN(v); LN(t)] (1536) → Linear 512 → GELU → Dropout → Linear 101 |
| `img_linear`, `txt_linear` | reference | linear probe 768 → 101 |
| `late_avg` | extra simple fusion (late) | mean of `img_mlp` and `txt_mlp` softmax, α = 0.5, no training |

**Training.** AdamW, weight decay 0.05, batch 512, ≤ 30 epochs, 1-epoch warmup + cosine, label smoothing 0.1, early stopping (patience 5) and checkpointing on validation macro-F1, seeds 42/43/44. Unimodal heads: lr 1e-3, dropout 0.3. `concat_mlp`: lr 1e-3, dropout 0.5, chosen on validation from lr ∈ {1e-3, 3e-4} × dropout ∈ {0.3, 0.5}. Title pooling chosen on validation: masked **mean-pool** (val macro-F1 0.8324 ± 0.0011) beats `[CLS]` (0.7782 ± 0.0019) by 5.42 pts.

**Hardware.** Feature extraction on NVIDIA L4 (train 79.3 s, val 24.7 s, test 34.8 s; peak 2.44 GB). Head training and evaluation on Tesla T4.

## 4. Results

Macro-F1 is the primary metric. Values are mean ± SD (ddof = 1) over 3 seeds. The official test was scored once, after every selection decision was locked on validation.

| Model | Val macro-F1 | Test macro-F1 | Clean-test macro-F1 | Test top-1 | Test top-5 |
|---|---|---|---|---|---|
| `img_linear` | 0.6058 ± 0.0016 | 0.6207 ± 0.0017 | 0.6074 ± 0.0012 | 0.6218 ± 0.0014 | 0.8249 ± 0.0008 |
| **`img_mlp`** (Unimodal A) | 0.6188 ± 0.0017 | **0.6422 ± 0.0007** | 0.6164 ± 0.0006 | 0.6419 ± 0.0007 | 0.8351 ± 0.0012 |
| `txt_linear` | 0.7987 ± 0.0003 | 0.7988 ± 0.0005 | 0.8012 ± 0.0004 | 0.7991 ± 0.0003 | 0.8695 ± 0.0001 |
| **`txt_mlp`** (Unimodal B) | 0.8324 ± 0.0011 | **0.8326 ± 0.0011** | 0.8328 ± 0.0012 | 0.8331 ± 0.0012 | 0.8895 ± 0.0009 |
| **`concat_mlp`** (Simple fusion) | 0.8923 ± 0.0004 | **0.8979 ± 0.0010** | 0.8956 ± 0.0012 | 0.8986 ± 0.0010 | 0.9634 ± 0.0003 |
| `late_avg` | 0.9069 ± 0.0013 | 0.9087 ± 0.0013 | 0.9048 ± 0.0014 | 0.9097 ± 0.0013 | 0.9711 ± 0.0006 |

Test sizes: val 13,017; test 21,683; clean test 18,971.

## 5. Preliminary findings

1. **The title is the stronger modality.** `txt_mlp` exceeds `img_mlp` by 19.04 pts test macro-F1. Frozen ImageNet features separate fine-grained dishes poorly; 72.08 % of titles contain the class phrase (M1 EDA).
2. **Fusion adds what neither modality has alone.** `concat_mlp` beats `txt_mlp` by **6.53 pts** on test and 6.27 pts on clean test, with seed SD ≤ 0.0012. The gain is far larger than seed variation; a paired significance test for this pair is planned for M3.
3. **Duplicates inflate image-only scores.** Moving from full to clean test lowers `img_mlp` by 2.58 pts but changes `txt_mlp` by +0.02 and `concat_mlp` by −0.23 pts. Train–test image duplicates mainly help the image model, so M3 reports both test sets.
4. **Intermediate concat fusion is not the best simple fusion.** Parameter-free `late_avg` beats `concat_mlp` by 1.08 pts on test. Concatenation lets the head lean on the title; M3 tests whether a gate fixes this.
5. **Concat fusion degrades sharply without the title.** With the title removed (image only), `concat_mlp` reaches 0.5164 test macro-F1, 12.57 pts below `img_mlp`; with the image removed it reaches 0.8088, 2.38 pts below `txt_mlp`. The head was never trained with a missing input; M3 addresses this with modality dropout.

## 6. Plan for M3

- Improved fusion: Gated Multimodal Unit with exclusive modality dropout (p = 0.15) and auxiliary unimodal losses; ablations without dropout, without auxiliary loss and without the gate.
- Paired tests (exact McNemar, bootstrap 95 % CI of the macro-F1 difference) against `concat_mlp` and the best unimodal model.
- Support/conflict analysis over the four image/title correctness groups, subgroup analysis (title contains the class phrase, boilerplate titles, title length), error taxonomy from 50 human-reviewed errors, and compute cost.

## 7. Deviations from the M1 proposal

M1 planned end-to-end fine-tuning and token-level cross-attention (~12 GPU-hours). With the remaining time, encoders are frozen and features cached once; every head then trains in minutes, which allows 3 seeds per configuration and the full ablation set. The improved fusion uses a feature-level gate instead of cross-attention. End-to-end fine-tuning moves to future work.

## 8. Reproducibility

```bash
cd assignment3/a3_m3
pip install -r requirements-a3.txt
python run_a3.py prepare  --repo ../.. --work <work_dir> --state <state_dir>
python run_a3.py extract  --repo ../.. --work <work_dir> --state <state_dir> --device cuda
python run_a3.py train    --repo ../.. --work <work_dir> --state <state_dir> --device cuda
python run_a3.py evaluate --repo ../.. --work <work_dir> --state <state_dir> --device cuda
python run_a3.py report   --repo ../.. --work <work_dir> --state <state_dir>
```

The Colab notebook [`A3_M3_Colab_Run.ipynb`](../a3_m3/notebooks/A3_M3_Colab_Run.ipynb) runs the same stages. `results/evaluation_metrics.json` records the commit, split hashes, seeds, GPU and library versions; the SHA-256 of `results/tables/metrics_by_seed.csv` (`624a5260…`) matches its `table_sha256`.

## 9. AI usage disclosure (M2)

| Tool | Stage | Purpose | Verification |
|---|---|---|---|
| ChatGPT | Pipeline code and tests (Phase 0); draft text | Generated the `a3_m3` package, tests and notebook; drafted report sections | Team ran tests (15 passed) and the Colab smoke test; numbers checked against output tables |
| Claude | Integration and M2 write-up | Integrated the code into the repo, fixed the notebook matplotlib backend, verified extraction and result tables, drafted this page and the PDF | Every number traced to `results/` files; table hash checked |
| Antigravity / Gemini | M1 | EDA notebook and proposal (see M1 page) | As recorded in M1 |

The team reviewed all AI-assisted content and is responsible for it. Full details: [AI_USAGE.md](../../AI_USAGE.md).
