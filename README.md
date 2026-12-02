# CO3133 - Deep Learning and Its Applications

Course projects by Group G-M10, Semester 261, at Ho Chi Minh City University of Technology (HCMUT), VNU-HCM.

## Course and team

**Faculty:** Faculty of Computer Science and Engineering  
**Instructor:** Lê Thành Sách  
**Group:** G-M10

| Member | Student ID | Role | Responsibilities |
|---|---|---|---|
| [Trần Gia Lâm](https://github.com/n1velo) | 2352670 | Leader | A1 team coordination, experimental pipeline, Colab A100 training runs, result analysis and final integration, including the RGB extension; A2 method, evaluation and compute planning; A3 multimodal pipeline, GMU fusion experiments, final report & slides. |
| [Nguyễn Hữu Cầu](https://github.com/cau26) | 2352129 | Member | A1 data analysis, EDA, MLP and related technical sections; A2 dataset analysis, duplicate and split review, and EDA report sections; A3 dataset proposal, EDA & leakage-free split, presentation delivery and submission coordination. |

## Assignments

| Assignment | Task | Current status | Details |
|---|---|---|---|
| A1 | Fashion-MNIST classification and RGB extension | Completed (M1 draft & M2 final) | [M1 draft](assignment1/a1_m1/assignment1.md) · [M2 final](assignment1/a1_m2/assignment1-final.md) |
| A2 | PASCAL VOC 2007 object detection | Completed (M1 proposal, M2 draft & M3 final) | [M1 proposal](assignment2/a2_m1/assignment2.md) · [M2 draft](assignment2/a2_m2/assignment2.md) · [M3 final](assignment2/a2_m3/assignment2-final.md) |
| A3 | Image–title classification on UPMC Food-101 | Completed (M1 proposal, M2 draft & M3 final) | [M1 proposal](assignment3/a3_m1/assignment3.md) · [M2 draft](assignment3/a3_m2/assignment3-draft.md) · [M3 final](assignment3/a3_m3/assignment3-final.md) |

---

## Assignment 1 - Foundations of Deep Learning Pipelines and Architectures

### Assignment 1 - M1 Draft

- [Assignment page](assignment1/a1_m1/assignment1.md)
- [PDF report](assignment1/a1_m1/G-M10_A1_Draft.pdf)
- [Recorded Colab notebook](assignment1/a1_m1/notebooks/A1_Colab_Run.ipynb)
- [Run provenance and verification](assignment1/a1_m1/COLAB_RUN.md)
- [Experiment outputs](assignment1/a1_m1/outputs/a1_t4/)

| Model | Validation accuracy | Validation macro-F1 | Selected epoch |
|---|---:|---:|---:|
| Linear | 86.62% | 0.8644 | 9 |
| MLP | 89.30% | 0.8924 | 9 |

These historical M1 checkpoints were selected by lowest validation loss and were not evaluated on the official test set in that run.

### Assignment 1 - M2 Final

- [Final study](assignment1/a1_m2/assignment1-final.md)
- [Report PDF](assignment1/a1_m2/output/pdf/G-M10_A1_Report_Reviewed_20261104.pdf)
- [Editable LaTeX source](assignment1/a1_m2/output/latex/G-M10_A1_Overleaf_Reviewed_20261104.zip)
- [Presentation slides](assignment1/a1_m2/output/presentation/G-M10_A1_Slides_Reviewed_20261104.pptx) · [Slides PDF](assignment1/a1_m2/output/presentation/G-M10_A1_Slides_Reviewed_20261104.pdf)
- [Vietnamese presentation script](assignment1/a1_m2/docs/a1_submission/VIDEO_SCRIPT_REVIEWED_20261104_VI.md)
- [A1 team contributions](assignment1/a1_m2/docs/a1_submission/CONTRIBUTIONS.md)
- [Matched A100 notebook](assignment1/a1_m2/notebooks/CO3133_Confirmatory_A100.ipynb)
- [Presentation video (YouTube)](https://youtu.be/m3I-ePEPrRI) (Title: `CO3133-Semester-261 - Group G-M10 - Assignment 1`)

The final study compares Linear, MLP, CNN, GRU and Transformer. The original official-test scores and the later checkpoint-selected validation results are reported separately. A matched follow-up adds 30 training runs and 90 checkpoint evaluations. The RGB extension retains both the earlier assessment and the prospectively locked 2,766-crop audit, including negative and uncertain findings.

---

## Assignment 2 - Deep Learning on Large-Scale Data and Specialized Tasks

**Task:** detect objects in RGB images on [PASCAL VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) (20 object classes) and predict class labels, confidence scores and bounding boxes.

### Assignment 2 - M1 Dataset Proposal

- [Proposal page](assignment2/a2_m1/assignment2.md) · [Proposal PDF](assignment2/a2_m1/outputs/a2_eda/20261006T225426_686818Z/G-M10_A2_Proposal.pdf)
- [EDA notebook](assignment2/a2_m1/notebooks/A2_EDA_VOC2007.ipynb) · [Recorded EDA run](assignment2/a2_m1/outputs/a2_eda/20261006T225426_686818Z/)
- [EDA observations and duplicate review](assignment2/a2_m1/outputs/a2_eda/20261006T225426_686818Z/EDA_NOTES_TO_COMPLETE.md)

### Assignment 2 - M2 Draft

- [M2 draft page](assignment2/a2_m2/assignment2.md)

### Assignment 2 - M3 Final

- [Final study](assignment2/a2_m3/assignment2-final.md)
- [Report PDF](assignment2/a2_m3/output/pdf/G-M10_A2_Report.pdf) · [Slides PDF](assignment2/a2_m3/output/presentation/G-M10_A2_Slides.pdf)
- [Vietnamese presentation script](assignment2/a2_m3/docs/a2_submission/VIDEO_SCRIPT_VI.md)
- [Presentation video (YouTube)](https://youtu.be/OF_lVbQw9zg) (Title: `CO3133-Semester-261 - Group G-M10 - Assignment 2`)
- [A2 AI usage](assignment2/a2_m3/AI_USAGE.md)

---

## Assignment 3 - Multimodal Deep Learning

**Task:** classify a recipe page into one of 101 dishes from its photo and English title (UPMC Food-101, `86,768` pairs).

### Assignment 3 - M1 Dataset Proposal

- [Proposal page](assignment3/a3_m1/assignment3.md) · [Proposal PDF](assignment3/a3_m1/G-M10_A3_Proposal.pdf)
- [EDA notebook](assignment3/a3_m1/notebooks/A3_EDA_Proposal.ipynb) · [EDA outputs](assignment3/a3_m1/outputs/a3_eda/)

### Assignment 3 - M2 Draft

- [M2 draft page](assignment3/a3_m2/assignment3-draft.md) · [Draft PDF](assignment3/a3_m2/G-M10_A3_Draft.pdf) · [Result tables](assignment3/a3_m2/results/)

### Assignment 3 - M3 Final

- [Final study](assignment3/a3_m3/assignment3-final.md)
- [Report PDF](assignment3/a3_m3/output/pdf/G-M10_A3_Report.pdf) · [Slides PDF](assignment3/a3_m3/output/presentation/G-M10_A3_Slides.pdf)
- [Vietnamese presentation script](assignment3/a3_m3/docs/a3_submission/VIDEO_SCRIPT_VI.md)
- [Presentation video (YouTube)](https://www.youtube.com/watch?v=JOoHR_bt4Ss) (Title: `CO3133-Semester-261 - Group G-M10 - Assignment 3`)
- [Experiment code](assignment3/a3_m3/) · [Colab notebook](assignment3/a3_m3/notebooks/A3_M3_Colab_Run.ipynb)

---

## AI Usage Disclosure

AI tools assisted with ideation, code development, error analysis, report writing and slide preparation; the team ran all experiments and is responsible for the submitted work. See [AI_USAGE.md](AI_USAGE.md).

## Submission

Report, notebook and output links document the team's work. Complete the required LMS submission separately; publishing files on GitHub does not submit the assignment to the LMS.
