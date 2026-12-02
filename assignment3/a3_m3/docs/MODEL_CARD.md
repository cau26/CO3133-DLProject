# Model card · Gated image–title food classifier

**Status.** Draft for a deployable prototype. The full-run selection and performance files must be matched to the actual exported head before this card accompanies a release.

## Intended use

Assign one of 101 dish categories to a food photograph and an English recipe or listing title. The CPU demo can rank candidates for human review, or replay a listing with one input removed. It exposes the top five softmax scores and the mean image/text mixing coefficients. These coefficients summarize vector mixing and do not establish causal attribution. Softmax calibration has not been established.

## Inputs, training and selection

The project uses an audited UPMC Food-101 mirror with 86,768 image–title pairs. The fixed partitions contain 52,068 training, 13,017 validation and 21,683 official-test items. The team identifies 18,971 clean-test items after excluding matches to official training. Labels come from the original M1 mapping. Uppercase/lowercase handling, HTML decoding, token truncation and crop policy follow the training package.

Frozen ConvNeXt-Tiny supplies the image feature. Frozen DistilBERT supplies the selected text representation. A 512-dimensional sigmoid gate mixes modality projections. The model learns missing-input vectors and uses auxiliary classifiers during head training. Selection uses validation macro-F1. The default demo head uses the predeclared seed 42. Reported three-seed results describe the experiment family; the exported checkpoint has its own single-seed scores.

| Release detail | Evidence to insert |
|---|---|
| Run, pooling and checkpoint digest | Run `full-a3b7e3cf4f4b94691e93`, text pooling `mean`, GMU seed 42 key `ccd7a6f39eac75d6ac`, checkpoint SHA-256 `01c6ec59…8fbc7b` (`results/selection.json`) |
| Class mapping identity | M1 `class_mapping.json`, SHA-256 `548e3d3a…14c038`; labels 0–100 match `splits/train.csv` |
| Revision and head configuration | Commit `4ad9d5f`; GMU, hidden 512, dropout 0.5, lr 3e-4, modality dropout 0.15, auxiliary weight 0.2 |

## Evaluation

| Question | Result |
|---|---|
| How well do three GMU seeds classify paired data? | Macro-F1 0.9140 ± 0.0003 (val), 0.9188 ± 0.0015 (test), 0.9172 ± 0.0016 (clean test); test top-1 0.9197 ± 0.0016, top-5 0.9718 ± 0.0006 |
| How does the exported head score? | Seed 42: macro-F1 0.9171 (test), 0.9154 (clean test) |
| What happens when a modality is missing? | Seed 42 test macro-F1 0.8238 without the image (−9.33 pts) and 0.6204 without the title (−29.67 pts); three-seed means 0.8260 and 0.6203 |
| Where does fusion correct or introduce errors? | Both experts right (11,703): 99.8 %; only image right (2,199): 82.3 %; only title right (6,375): 96.2 %; both wrong (1,406): 19.9 % (`support_conflict.csv`) |
| How long does one prediction take? | CPU, 6 threads, batch 1: median 54.8 ms, p95 80.6 ms; NVIDIA L4 batch 1: 20.0 ms (`latency.csv`) |

The timing protocol starts from in-memory inputs. A browser request can also incur upload, queue and display time.

## Limitations and bias

English recipe-page titles frequently contain the class name. A class-name substring occurs in 72.08% of audited titles, and repeated boilerplate can obscure useful cues. The fixed food taxonomy can underrepresent regional dishes and cuisines. A prevalence claim about Western foods would require an explicit cuisine-level audit. Center cropping may discard a side dish or a distinguishing garnish. A category absent from the taxonomy still receives a known-class prediction. The benchmark provides no external validation for Vietnamese merchant listings or unknown dishes.

## Out-of-scope use and data handling

Use the demo to inspect classification behavior. It has no labels for allergens, ingredients, dietary suitability, calories, serving size or medical outcomes. Obtain rights to any images displayed. Use a licensed or team-created example for a public demonstration. Keep personal photos, raw review sheets and account information out of release materials.
