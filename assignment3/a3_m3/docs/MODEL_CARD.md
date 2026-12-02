# Model card · Gated image–title food classifier

**Status.** Draft for a deployable prototype. The full-run selection and performance files must be matched to the actual exported head before this card accompanies a release.

## Intended use

Assign one of 101 dish categories to a food photograph and an English recipe or listing title. The CPU demo can rank candidates for human review, or replay a listing with one input removed. It exposes the top five softmax scores and the mean image/text mixing coefficients. These coefficients summarize vector mixing and do not establish causal attribution. Softmax calibration has not been established.

## Inputs, training and selection

The project uses an audited UPMC Food-101 mirror with 86,768 image–title pairs. The fixed partitions contain 52,068 training, 13,017 validation and 21,683 official-test items. The team identifies 18,971 clean-test items after excluding matches to official training. Labels come from the original M1 mapping. Uppercase/lowercase handling, HTML decoding, token truncation and crop policy follow the training package.

Frozen ConvNeXt-Tiny supplies the image feature. Frozen DistilBERT supplies the selected text representation. A 512-dimensional sigmoid gate mixes modality projections. The model learns missing-input vectors and uses auxiliary classifiers during head training. Selection uses validation macro-F1. The default demo head uses the predeclared seed 42. Reported three-seed results describe the experiment family; the exported checkpoint has its own single-seed scores.

| Release detail | Evidence to insert |
|---|---|
| Run, pooling and checkpoint digest | ⟪TBD: run_id, pool and finals[gmu,42].checkpoint_sha256 — nguồn: selection.json⟫ |
| Class mapping identity | ⟪TBD: SHA-256 of the class mapping verified against M1 label/annotation pairs — nguồn: verified class_mapping.json⟫ |
| Revision and head configuration | ⟪TBD: commit, config_hash and spec — nguồn: runs/selected_key/metrics.json⟫ |

## Evaluation

| Question | Result |
|---|---|
| How well do three GMU seeds classify paired data? | ⟪TBD: top-1, macro-F1, top-5, mean ± sample SD for val/test/clean_test — nguồn: results_main.csv⟫ |
| How does the exported head score? | ⟪TBD: seed 42 full and clean macro-F1 — nguồn: metrics_by_seed.csv⟫ |
| What happens when a modality is missing? | ⟪TBD: paired-minus-missing macro-F1 for each input — nguồn: metrics_by_seed.csv⟫ |
| Where does fusion correct or introduce errors? | ⟪TBD: group counts and fusion accuracy — nguồn: support_conflict.csv⟫ |
| How long does one prediction take? | ⟪TBD: CPU model benchmark, median/p95 in ms, CPU thread count — nguồn: latency.csv⟫ |

The timing protocol starts from in-memory inputs. A browser request can also incur upload, queue and display time.

## Limitations and bias

English recipe-page titles frequently contain the class name. A class-name substring occurs in 72.08% of audited titles, and repeated boilerplate can obscure useful cues. The fixed food taxonomy can underrepresent regional dishes and cuisines. A prevalence claim about Western foods would require an explicit cuisine-level audit. Center cropping may discard a side dish or a distinguishing garnish. A category absent from the taxonomy still receives a known-class prediction. The benchmark provides no external validation for Vietnamese merchant listings or unknown dishes.

## Out-of-scope use and data handling

Use the demo to inspect classification behavior. It has no labels for allergens, ingredients, dietary suitability, calories, serving size or medical outcomes. Obtain rights to any images displayed. Use a licensed or team-created example for a public demonstration. Keep personal photos, raw review sheets and account information out of release materials.
