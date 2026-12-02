# Assignment 3 - M3 Final Report: Multimodal Food Classification on UPMC Food-101

**Multimodal Deep Learning: Representation, Fusion, and Evaluation**

**University:** Ho Chi Minh City University of Technology (HCMUT), VNU-HCM  
**Faculty:** Faculty of Computer Science and Engineering  
**Course:** CO3133 - Deep Learning and Its Applications, Semester 261  
**Instructor:** Lê Thành Sách  
**Group:** G-M10

| Member | Student ID | Role | M3 Final Responsibilities |
|---|---|---|---|
| Trần Gia Lâm | 2352670 | Leader | Multimodal pipeline (`a3/`), frozen-encoder feature caching, GMU & fusion experiments, ablation/significance analysis, final report & slides |
| Nguyễn Hữu Cầu | 2352129 | Member | UPMC Food-101 EDA, SHA-256/dHash duplicate audit & leakage-free split (`52,068 / 13,017 / 21,683`), presentation delivery, repository & submission coordination |

**Supporting Deliverables:**
- **Final PDF Report (LMS):** [`output/pdf/G-M10_A3_Report.pdf`](output/pdf/G-M10_A3_Report.pdf)
- **Presentation Slides:** [`output/presentation/G-M10_A3_Slides.pdf`](output/presentation/G-M10_A3_Slides.pdf)
- **Vietnamese Presentation Script:** [`docs/a3_submission/VIDEO_SCRIPT_VI.md`](docs/a3_submission/VIDEO_SCRIPT_VI.md)
- **YouTube Video:** [https://youtu.be/6ezD2ynau5A](https://youtu.be/6ezD2ynau5A) (Title: `CO3133-Semester-261 - Group G-M10 - Assignment 3`)
- **Colab Notebook:** [`notebooks/A3_M3_Colab_Run.ipynb`](notebooks/A3_M3_Colab_Run.ipynb)
- **M1 Proposal & M2 Draft Archives:** [`../a3_m1/`](../a3_m1/) · [`../a3_m2/`](../a3_m2/)

---

## Part 1. Problem Formulation, Dataset & Leakage-Controlled Split

### 1.1. Problem Statement
Each sample in **UPMC Food-101** pairs a dish photograph with its English recipe webpage title (`recipe_id`) and assigns one of **101 food categories**. The primary evaluation metric is **Macro-F1** across all 101 classes, reported alongside **Top-1** and **Top-5 Accuracy**.

### 1.2. Dataset & Leakage Audit
- **Total Valid Pairs:** `86,768` (`0` corrupt/missing images, `0` empty titles, `100%` RGB).
- **Leakage-Free Train/Val Split:** Grouped by `recipe_id` and exact SHA-256 / perceptual dHash ($\text{dist} \le 3$) clusters using `StratifiedGroupKFold` (`52,068` train / `13,017` val; `0` cross-split duplicate images).
- **Official Test & Clean Test:** Official test contains `21,683` pairs. Because the original UPMC Food-101 release contains duplicate images overlapping with training, we also report a de-duplicated **Clean Test** subset (`18,971` pairs, removing `2,712` overlapping images).
- **Text Signal Observation:** `72.08%` of titles contain the exact class phrase, while `27.92%` are generic or noisy (e.g., blog titles or `#NAME?`), requiring visual evidence.

---

## Part 2. Methodology & Experimental Setup

- **Frozen Encoders (94.2M total params):** `ConvNeXt-Tiny` (768-d image feature) + `DistilBERT` mean-pool (768-d title feature; chosen on validation over `[CLS]` by `+5.4` pts). Features are extracted once and cached, enabling `<20 s` per head training and 3-seed evaluation (`seeds = 42, 43, 44`).
- **Models Compared (Head params: 0.08M–1.73M):**
  1. **Unimodal A (`img_linear`, `img_mlp`):** Image-only classifier on 768-d `ConvNeXt-Tiny` features.
  2. **Unimodal B (`txt_linear`, `txt_mlp`):** Text-only classifier on 768-d `DistilBERT` mean-pool features.
  3. **Simple Fusion (`concat_mlp`, `late_avg`):** Concatenated 1536-d MLP and probability-level late averaging.
  4. **Improved Multimodal (`gmu`):** Gated Multimodal Unit projecting each modality to 512-d with a per-sample learned gate $z$, **Modality Dropout ($p=0.15$)** with learned missing-modality vectors, and auxiliary unimodal losses.
- **Training Protocol:** `AdamW`, batch size `512`, up to `30` epochs, warmup + cosine schedule, label smoothing `0.1`, early stopping on validation Macro-F1; single-shot test evaluation with McNemar and bootstrap tests.

---

## Part 3. Experimental Results (3-Seed Mean ± Std)

### 3.1. Main Results (Validation, Official Test & Clean Test)

| Model | Val Macro-F1 (`n=13,017`) | Official Test Macro-F1 (`n=21,683`) | Clean Test Macro-F1 (`n=18,971`) | Official Test Top-1 | Official Test Top-5 |
|---|---:|---:|---:|---:|---:|
| `img_linear` | 0.6058 ± 0.0016 | 0.6207 ± 0.0017 | 0.6074 ± 0.0012 | 0.6218 ± 0.0014 | 0.8249 ± 0.0008 |
| `img_mlp` | 0.6188 ± 0.0017 | 0.6422 ± 0.0007 | 0.6164 ± 0.0006 | 0.6419 ± 0.0007 | 0.8351 ± 0.0012 |
| `txt_linear` | 0.7987 ± 0.0003 | 0.7988 ± 0.0005 | 0.8012 ± 0.0004 | 0.7991 ± 0.0003 | 0.8695 ± 0.0001 |
| `txt_mlp` | 0.8324 ± 0.0011 | 0.8326 ± 0.0011 | 0.8328 ± 0.0012 | 0.8331 ± 0.0012 | 0.8895 ± 0.0009 |
| `concat_mlp` | 0.8923 ± 0.0004 | 0.8979 ± 0.0010 | 0.8956 ± 0.0012 | 0.8986 ± 0.0010 | 0.9634 ± 0.0003 |
| `late_avg` | 0.9069 ± 0.0013 | 0.9087 ± 0.0013 | 0.9048 ± 0.0014 | 0.9097 ± 0.0013 | 0.9711 ± 0.0006 |
| **`gmu`** | **0.9140 ± 0.0003** | **0.9188 ± 0.0015** | **0.9172 ± 0.0016** | **0.9197 ± 0.0016** | **0.9718 ± 0.0006** |

- **GMU** outperforms `txt_mlp` by **`+8.62` pts** and `concat_mlp` by **`+2.09` pts** on Official Test Macro-F1 (McNemar $p \approx 2 \times 10^{-43}$), and preserves its lead on Clean Test (`0.9172`).

### 3.2. Ablation & Missing-Modality Robustness (Official Test Macro-F1)

| Variant / Condition | Official Test Macro-F1 | Clean Test Macro-F1 | Key Takeaway |
|---|---:|---:|---|
| `gmu` (full, paired) | **0.9188 ± 0.0015** | **0.9172 ± 0.0016** | Best overall |
| `gmu_no_drop` (no modality dropout) | 0.9128 ± 0.0005 | 0.9109 ± 0.0005 | −0.60 pts |
| `gmu_no_gate` (no gate) | 0.9126 ± 0.0006 | 0.9104 ± 0.0007 | −0.62 pts |
| `gmu_no_aux` (no auxiliary loss) | 0.9171 ± 0.0022 | 0.9154 ± 0.0023 | Seed-dependent, no clear gain |
| `concat_mlp` — missing title (image only) | 0.5164 ± 0.0049 | 0.5051 ± 0.0055 | Collapses without title |
| **`gmu` — missing title (image only)** | **0.6203 ± 0.0016** | **0.6029 ± 0.0014** | **+10.4 pts over `concat_mlp`**, near `img_mlp` (`0.6422`) |
| `concat_mlp` — missing image (title only) | 0.8088 ± 0.0015 | 0.8104 ± 0.0013 | Moderate degradation |
| **`gmu` — missing image (title only)** | **0.8260 ± 0.0023** | **0.8274 ± 0.0024** | Near `txt_mlp` (`0.8326`) |

### 3.3. Modality Interaction, Error Analysis & Compute Cost
- **Support vs. Conflict (Test, seed 42):** `54%` both unimodal models agree (support); `39.5%` conflict. When only image is right, `gmu` achieves `82.3%` vs. `concat_mlp` `73.5%`, with the image gate automatically rising from `0.34` to `0.55`. When both unimodals are wrong, `gmu` still recovers `19.9%` vs. `late_avg` `3.2%`. On `1,195` strong-conflict samples, `gmu` reaches `91.6%` vs. `concat_mlp` `85.4%`.
- **Error Analysis (50 random GMU errors):** `44%` uninformative title, `26%` misleading title, `12%` ambiguous/noisy image, `10%` visually similar dishes (`tuna_tartare`/`beef_tartare`, `sushi`/`sashimi`, `gyoza`/`dumplings`); accuracy drops from `98.2%` (title contains dish name) to `75.2%` otherwise; at least `16%` stem from noisy labels/images.
- **Compute Cost:** GMU checkpoint is `6.9 MB`, trains in `~20 s` on cached features, and runs end-to-end in `55 ms` (CPU) / `20 ms` (GPU) — matching `concat_mlp` latency.

---

## AI Usage Disclosure
AI coding and writing assistance was used for pipeline scaffolding, LaTeX formatting, and editing documentation. All dataset audits, feature extractions, 3-seed training runs, ablations, and statistical tests were executed and verified directly on the UPMC Food-101 dataset. See [`../../AI_USAGE.md`](../../AI_USAGE.md).
