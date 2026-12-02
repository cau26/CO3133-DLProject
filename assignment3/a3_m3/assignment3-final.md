# Assignment 3 - M3 Final: Gated Image–Title Fusion for Food Classification

**University:** Ho Chi Minh City University of Technology, VNU-HCM  
**Faculty:** Faculty of Computer Science and Engineering  
**Course:** Deep Learning and Its Applications - CO3133, Semester 261  
**Instructor:** Lê Thành Sách  
**Group:** G-M10

| Member | Student ID | Role |
|---|---|---|
| Trần Gia Lâm | 2352670 | Leader |
| Nguyễn Hữu Cầu | 2352129 | Member |

**Deliverables:** [Report PDF](output/pdf/G-M10_A3_Report.pdf) · [Slides PDF](output/presentation/G-M10_A3_Slides.pdf) · [Presentation video (YouTube)](@@VIDEO_URL@@) · [Source code](.) · [Result tables and figures](results/) · [AI usage](AI_USAGE.md)  
**Earlier milestones:** [M1 proposal](../a3_m1/assignment3.md) · [M2 draft](../a3_m2/assignment3-draft.md)

## Results at a glance

| Model | Test macro-F1 | Clean-test macro-F1 | Title removed | Image removed |
|---|---|---|---|---|
| Image only (`img_mlp`) | 0.6422 | 0.6164 | – | – |
| Title only (`txt_mlp`) | 0.8326 | 0.8328 | – | – |
| Concatenation (`concat_mlp`) | 0.8979 | 0.8956 | 0.5164 | 0.8088 |
| Late averaging (`late_avg`) | 0.9087 | 0.9048 | – | – |
| **Gated Multimodal Unit (`gmu`)** | **0.9188** | **0.9172** | **0.6203** | **0.8260** |

Mean over seeds 42/43/44. GMU beats the best single modality by **8.62** points and concatenation by **2.09** points (exact McNemar p = 2.0·10⁻⁴³, bootstrap 95 % CI of ΔF1 [+1.71, +2.27]).

## 1. Problem

Classify a recipe page into one of 101 dishes from its photo and English title, ŷ = argmax p(y | image, title). The same setting arises when a food-delivery or e-commerce platform categorizes a listing from its picture and title. We ask which modality carries the signal, whether and how fusion helps, and how a model behaves when one input is missing. Macro-F1 over 101 classes is the primary metric.

## 2. Dataset and EDA

- **UPMC Food-101** (HF mirror `kkim0451/UPMC-Food101`, revision `a417bd8f`): 86,768 valid image–title pairs, 0 corrupt images, 0 empty titles.
- Titles: median 7 words; 72.08 % contain the class phrase; 14.62 % contain HTML entities; many are blog or site names.
- Duplicates: 2,491 exact SHA-256 groups and 11,698 near-duplicate pairs (dHash ≤ 3).
- **Split (from M1):** train 52,068 / validation 13,017 via `StratifiedGroupKFold` over duplicate clusters (zero overlap); official test 21,683.
- **Clean test:** official-test images with an exact or near-duplicate in official train are removed, leaving 18,971.

Full EDA: [M1 page](../a3_m1/assignment3.md) and report Part 1.

## 3. Methodology

- **Encoders (frozen):** torchvision ConvNeXt-Tiny ImageNet-1K (resize 256, crop 224) → 768-d pooled vector; `distilbert-base-uncased`, `html.unescape`, max length 64, masked mean pooling → 768-d. Features are extracted once and cached.
- **Unimodal A/B:** LayerNorm → Linear(768,512) → GELU → Dropout → Linear(512,101) on image or title.
- **Simple fusion:** concatenation of the two normalized vectors (1536) → MLP. **Late fusion:** mean of the two unimodal softmax outputs.
- **Improved fusion (GMU):** per-modality projection to 512-d, gate z = σ(W[h_v; h_t]), h = z⊙h_v + (1−z)⊙h_t, MLP classifier; exclusive **modality dropout** (p = 0.15) with a learned missing vector; **auxiliary** unimodal losses (weight 0.2 each).
- **Deviation from M1:** the proposal planned end-to-end fine-tuning and token-level cross-attention (~12 GPU-hours). We froze the encoders to afford three seeds per configuration and a full ablation set; the gate replaces cross-attention.

## 4. Experimental setup

AdamW (weight decay 0.05), batch 512, ≤ 30 epochs, 1-epoch warmup + cosine, label smoothing 0.1, early stopping (patience 5) and checkpointing on validation macro-F1, seeds 42/43/44. Selection on validation only: mean pooling beats `[CLS]` by 5.42 points; grid lr ∈ {1e-3, 3e-4} × dropout ∈ {0.3, 0.5} picked lr 1e-3/dropout 0.5 for concatenation and lr 3e-4/dropout 0.5 for GMU. The plan and all 27 checkpoint digests were locked before the official test was scored once. Feature extraction ran on an NVIDIA L4 (138.8 s for all splits); heads trained on a Tesla T4.

| Experiment | Hypothesis | Changed | Fixed | Criterion |
|---|---|---|---|---|
| E1 unimodal vs fusion | Image and title are complementary | Input modalities | Encoders, training recipe, seeds | Fusion > best unimodal on test and clean test for every seed |
| E2 GMU vs concat | A gate uses the image better when the title is weak | Fusion operator | Features, recipe, seeds | Positive ΔF1 for every seed, McNemar p < 0.05 |
| A1–A3 | Dropout, aux loss and gate each help | One GMU component removed | Everything else | Sign-consistent ΔF1 over seeds |
| A4 | GMU degrades less without one input | Input removed at test time | Trained checkpoints | Drop vs paired input |
| A5 | Mean pooling suits a frozen encoder | Text pooling | Text MLP recipe | Validation macro-F1 |

## 5. Results

Values are macro-F1, mean ± SD over three seeds ([`results_main.csv`](results/tables/results_main.csv)).

| Model | Validation | Official test | Clean test |
|---|---|---|---|
| `img_linear` | 0.6058 ± 0.0016 | 0.6207 ± 0.0017 | 0.6074 ± 0.0012 |
| `img_mlp` | 0.6188 ± 0.0017 | 0.6422 ± 0.0007 | 0.6164 ± 0.0006 |
| `txt_linear` | 0.7987 ± 0.0003 | 0.7988 ± 0.0005 | 0.8012 ± 0.0004 |
| `txt_mlp` | 0.8324 ± 0.0011 | 0.8326 ± 0.0011 | 0.8328 ± 0.0012 |
| `late_avg` | 0.9069 ± 0.0013 | 0.9087 ± 0.0013 | 0.9048 ± 0.0014 |
| `concat_mlp` | 0.8923 ± 0.0004 | 0.8979 ± 0.0010 | 0.8956 ± 0.0012 |
| **`gmu`** | **0.9140 ± 0.0003** | **0.9188 ± 0.0015** | **0.9172 ± 0.0016** |

**Ablations** (GMU minus variant, test, points): no modality dropout +0.60 ± 0.20; no gate +0.62 ± 0.10; no auxiliary loss +0.18 ± 0.33 (sign changes across seeds → no reliable effect).

**Missing modality** (test): without the title, concatenation falls to 0.5164 while GMU keeps 0.6203 (image specialist 0.6422); without the image, GMU reaches 0.8260 (title specialist 0.8326).

**Compute:** frozen encoders 94.2M parameters; GMU head 1.73M, 6.9 MB, 19.6 s to train. End-to-end latency 54.8 ms on CPU and 20.0 ms on GPU at batch 1, identical to concatenation.

## 6. Comparison and discussion

- The title is the stronger modality (+19.04 points over the image), but the image still adds **8.6 points** on top of it.
- **Support vs conflict** (test, seed 42): in 54.0 % of samples both experts are right and every fusion keeps it. In the 10.1 % where only the image is right, concatenation recovers 73.5 % and GMU 82.3 %, and GMU's mean image gate rises to 0.55 (0.34 when only the title is right). When both experts are wrong, GMU is still right 19.9 % of the time versus 3.2 % for late averaging. On 1,195 strong conflicts GMU is right 91.6 % versus 85.4 % for concatenation.
- Late averaging beats concatenation by 1.08 points: concatenation over-trusts weak titles. The gate-free ablation shows that per-modality projections explain about two thirds of GMU's gain over concatenation.
- Train–test image duplicates inflate image-only scores by 2.6 points, but every fusion conclusion holds on the clean test.

## 7. Error analysis

- Titles without the class phrase (27.9 % of test) drop GMU accuracy from 98.2 % to 75.2 %.
- Weakest classes: `sashimi` (F1 0.695), `beef_tartare` (0.700), `tuna_tartare` (0.777). Top confusions: tuna→beef tartare (19), sushi→sashimi (14), gyoza→dumplings (10).
- 50 random GMU errors: uninformative title 44 %, misleading title 26 %, ambiguous or noisy image 12 %, visual confusion 10 %, duplicate-related 4 %, other 4 %. Labels were drafted with AI assistance and accepted by the team; 9 were judged from the image, 2 from duplicate tables, 39 from title and predictions.

![Conflicts corrected by GMU](results/figures/conflict_corrected.jpg)

## 8. Limitations and conclusion

Encoders are frozen and pooled, so the image model is weak and patch–token correspondences are lost; data are English recipe pages with class names often in the title; at least 16 % of sampled errors stem from noisy labels or images. A gated two-branch head on frozen ConvNeXt-Tiny and DistilBERT features reaches 0.9188 macro-F1, 8.6 points above the best single modality and 2.1 above concatenation, and stays usable when the title is missing. Next steps: fine-tune the image encoder, add token-level cross-attention, and test on real merchant titles.

## 9. Reproducibility

```bash
cd assignment3/a3_m3
pip install -r requirements-a3.txt     # torch 2.8.0, torchvision 0.23.0, transformers 4.56.2
python run_a3.py prepare  --repo ../.. --work <work_dir> --state <state_dir>
python run_a3.py extract  --repo ../.. --work <work_dir> --state <state_dir> --device cuda
python run_a3.py train    --repo ../.. --work <work_dir> --state <state_dir> --device cuda
python run_a3.py evaluate --repo ../.. --work <work_dir> --state <state_dir> --device cuda
python run_a3.py report   --repo ../.. --work <work_dir> --state <state_dir>
python run_a3.py analyze  --repo ../.. --work <work_dir> --state <state_dir> --device cuda
```

The Colab notebook [`notebooks/A3_M3_Colab_Run.ipynb`](notebooks/A3_M3_Colab_Run.ipynb) runs the same stages. Configurations: [`configs/`](configs/). Seeds: 42, 43, 44. Run ID `full-a3b7e3cf4f4b94691e93`, commit `4ad9d5f`; [`results/evaluation_metrics.json`](results/evaluation_metrics.json) records split hashes, GPU and library versions, and [`results/selection.json`](results/selection.json) lists the selected configuration and checkpoint key of every final run. Encoders are public pretrained weights. The selected GMU head (seed 42, 6.9 MB) is committed in [`artifacts/runs/ccd7a6f39eac75d6ac/`](artifacts/runs/ccd7a6f39eac75d6ac/) with its metadata; it powers the Gradio demo in [`demo/`](demo/). Other heads are reproduced by `train` in under 20 s each, and the team keeps all original checkpoints on Google Drive.

## 10. AI usage disclosure

ChatGPT generated the pipeline code, tests and Colab notebook, drafted report Parts 1–2 and drafted the error-cause labels. Claude integrated and verified the code and results, wrote the M2 draft, report Part 3, slides, video script and this page, and finalized the error labels. Antigravity/Gemini supported the M1 EDA and proposal. The team executed all experiments and is responsible for the submission. Details: [AI_USAGE.md](AI_USAGE.md).

## 11. Team contributions

| Member | Contributions |
|---|---|
| Trần Gia Lâm (Leader) | Planned the A3 study and experimental design; ran feature extraction, training, evaluation and analysis on Colab; directed and checked the AI-assisted code integration and result verification; wrote and verified report Part 3; reviewed the error taxonomy; presents slides 1–6 |
| Nguyễn Hữu Cầu (Member) | M1 EDA and dataset proposal; maintains the GitHub repository and Pages site; reviewed report Parts 1–2, the slides and the model card; presents slides 7–12; submits the report on LMS |
