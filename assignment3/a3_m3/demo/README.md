# Running the A3 CPU demo

## Local run

Everything the demo needs is in the repository: `artifacts/selection.json`, the M1 `artifacts/class_mapping.json`, and the selected GMU head (seed 42) in `artifacts/runs/ccd7a6f39eac75d6ac/` (`best.pt`, SHA-256 `01c6ec59…8fbc7b`, validation macro-F1 0.9138, best epoch 22). The app checks the run ID, key, checkpoint digest, pooling, hyperparameters and configuration hash before loading.

From `assignment3/a3_m3/`:

```bash
python -m venv .venv-demo
. .venv-demo/bin/activate            # Windows: .venv-demo\Scripts\activate
python -m pip install -r demo/requirements.txt
python demo/app.py
```

On first use the app downloads the public ConvNeXt-Tiny and DistilBERT weights. Encoders run in fp32 on CPU, while the cached training features used fp16 on GPU, so probabilities can differ slightly from the reported test predictions.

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
