# Running the A3 CPU demo

## Local checkout

Place `demo_app.py` at `assignment3/a3_m3/demo/app.py` and `demo_requirements.txt` at `assignment3/a3_m3/demo/requirements.txt`. The sibling directories `a3/` and `configs/` must come from the same training checkout. The demo imports the training package's encoder builders and GMU loader.

Use a full run's `selection.json`. For the demonstration, the default seed is 42. Resolve the sole entry with `model == "gmu"` and the selected seed inside `finals`. Copy its `runs/<key>/best.pt` and `runs/<key>/metrics.json` alongside the plan preserving those relative paths. Copy the original M1 `class_mapping.json` and check all 101 index/name pairs against the distinct `label,annotation` pairs in the original M1 train CSV. Never infer class order by alphabetizing labels.

From the A3 directory on Linux CPU:

```bash
python -m venv .venv-demo
. .venv-demo/bin/activate
python -m pip install -r demo/requirements.txt
export A3_RUN="$PWD/artifacts"
export A3_LABELS="$A3_RUN/class_mapping.json"
export A3_SEED=42
python demo/app.py
```

`artifacts/` contains `selection.json`, `class_mapping.json` and the two files in `runs/<key>/`. The corresponding `configs/features.yaml` and `configs/heads.yaml` must match the training run. On first launch, encoder weights and tokenizer files are downloaded when the first valid request is made. Further requests reuse the loaded models in the process.

## Verify before recording

1. Check the plan identifies a full run, the GMU checkpoint matches the selected seed and its SHA-256 is correct. The app checks these conditions along with the configuration hash.
2. Try one paired listing, then the same listing with the image removed and with the title removed. Top-five entries should follow descending softmax probability. Both gate values should sum to one up to rounding. A blank input or checked box masks that modality; disabling both produces a user-facing error.
3. Use a class map checked against the M1 manifest. Save a screenshot of a real, display-cleared example after loading the trained head. CPU fp32 encoder execution can differ slightly from CUDA fp16 autocast used during cache extraction; review material disagreements against the same checkpoint.
4. For the video, report gate values as mean mixing coefficients. Report a batch-1 timing from the recorded benchmark separately from any observed browser waiting time.

## Hugging Face Spaces

If the team elects to host the demo, create a private Gradio Space for review. At the Space root put `app.py`, `requirements.txt`, the matching `a3/` and `configs/` directories, and the minimal `artifacts/` layout described above. The default paths work from that layout. Include this front matter in the Space's `README.md`:

```yaml
---
title: Food category classifier
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
python_version: "3.11"
---
```

Keep the private review sheets, raw dataset, Drive paths, identity-bearing files and credentials out of the Space. Confirm the actual head's usage rights and the rights to any displayed images before sharing. Local testing of this package does not establish a successful hosted deployment.

[Hugging Face Gradio Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-gradio)
