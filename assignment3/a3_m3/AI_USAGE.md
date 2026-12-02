# AI Usage Disclosure — Assignment 3 (Multimodal, M1–M3)

**Course:** CO3133 - Deep Learning and Its Applications (Semester 261) · **Group:** G-M10

| Field | Antigravity / Gemini | ChatGPT | Claude (Opus 5.5, claude.ai) |
|---|---|---|---|
| Human user | Group G-M10 | Nguyễn Hữu Cầu | Nguyễn Hữu Cầu |
| Stage | M1 proposal | Phase 0 code; drafting (M3) | Planning, integration, verification, M2/M3 writing |
| Purpose | EDA notebook and proposal text (as recorded in [the M1 page](../a3_m1/assignment3.md)) | Generate the `a3_m3` package, CLI, configs, tests and Colab notebook; draft report Parts 1–2, slide outline, video notes, model card, Gradio demo; draft the 50 error-cause labels; push the bundles to GitHub | Write the experiment plan; integrate the code; fix the notebook plotting backend (`4ad9d5f`); verify extraction and result receipts; write the M2 page and PDF, report Part 3, slides, video script, this page and the A3 web page; finalize error labels |
| Affected material | `assignment3/a3_m1/` | `assignment3/a3_m3/a3/`, `run_a3.py`, `configs/`, `tests/`, `notebooks/`, `output/latex/part1_part2.tex` (edited by Claude), `demo/`, `docs/MODEL_CARD.md`, `results/error_review_labeled.csv` | `assignment3/a3_m2/`, `output/latex/part3.tex`, `output/presentation/`, `docs/VIDEO_SCRIPT_VI.md`, `assignment3-final.md`, landing-page edits |
| Representative prompt | "Run EDA on UPMC Food-101 and draft the dataset proposal" | "Build the frozen-encoder experiment with validation-only selection; draft the written material without inserting unmeasured results" | "Check the repo against the handbook and say what to do first"; "Verify these result tables and write the M2 draft"; "Do the error labels, we are out of time" |
| How output was revised / verified | Team reviewed EDA outputs and proposal | 15/15 pytest checks on CPU and the Colab smoke test before the full run; full-run tables checked by Claude against `selection.json`, the evaluation lock and the `table_sha256` of `metrics_by_seed.csv` | Every number recomputed from `results/tables/*.csv` (per-seed deltas, ordering per seed, McNemar counts); two arithmetic errors found and corrected before release; compiled PDFs inspected page by page |
| Final verifier | Group G-M10 | Group G-M10 | Group G-M10 |
| Verification sources | M1 notebook outputs | Test log, smoke receipt, `extract_meta.json` | `results/` (tables, selection, evaluation lock, extract receipt), Git history |

**Error-taxonomy labels.** The 50 error causes in `results/error_review_labeled.csv` were drafted by ChatGPT and finalized by Claude at the team's request. Nine were judged from the image, two from the M1 duplicate tables and 39 from titles, predictions and duplicate flags; the report states this.

**Not AI-generated.** All experiments were executed by the team on Google Colab (NVIDIA L4 and Tesla T4). All reported numbers come from run `full-a3b7e3cf4f4b94691e93` at commit `4ad9d5f`.

**Responsibility.** Group G-M10 reviewed all AI-assisted content and takes full responsibility for the code, results and submitted deliverables.
