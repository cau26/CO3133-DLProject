"""CPU demo for the validation-selected GMU from the A3 experiment package."""

import html
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE.parent) if (p / "a3/models.py").is_file()), None)
if ROOT is None:
    raise RuntimeError("Place this app next to a3/ or in its sibling demo/ directory.")
sys.path.insert(0, str(ROOT))
from a3.common import digest
from a3.features import build_encoders, encode_titles
from a3.train import load_head


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def names_from_mapping(data, classes):
    """Read explicit index-to-name, name-to-index, or ordered class lists."""
    if isinstance(data, dict):
        wrappers = (
            "idx_to_class",
            "id_to_class",
            "label_to_class",
            "class_to_idx",
            "class_to_id",
            "class_to_label",
            "label2id",
            "id2label",
            "classes",
            "class_names",
            "class_to_index",
            "index_to_class",
            "idx_to_annotation",
            "annotation_to_idx",
            "label_to_annotation",
            "annotation_to_label",
        )
        found = [names_from_mapping(data[k], classes) for k in wrappers if k in data]
        if found:
            if any(x != found[0] for x in found):
                raise ValueError("Inconsistent class mappings.")
            return found[0]
    if isinstance(data, list) and all(isinstance(x, str) for x in data):
        mapping = dict(enumerate(data))
    elif isinstance(data, list) and all(
        isinstance(r, dict) and {"label", "annotation"} <= r.keys() for r in data
    ):
        if len(data) != classes:
            raise ValueError("Unexpected class count in record list.")
        mapping = {int(r["label"]): r["annotation"] for r in data}
    elif isinstance(data, dict) and all(str(k).isdecimal() for k in data):
        mapping = {int(k): v for k, v in data.items()}
    elif isinstance(data, dict) and all(str(v).isdecimal() for v in data.values()):
        mapping = {int(v): k for k, v in data.items()}
    else:
        raise ValueError(
            "Unrecognized class mapping. Verify against M1 label and annotation columns."
        )
    if len(data) != classes or set(mapping) != set(range(classes)):
        raise ValueError("Class indices must cover each output once.")
    names = [mapping[k] for k in range(classes)]
    if not all(isinstance(x, str) and x.strip() for x in names) or len(set(names)) != classes:
        raise ValueError("Each output needs one distinct, nonempty category.")
    return names


@lru_cache(maxsize=1)
def runtime():
    run = Path(os.environ.get("A3_RUN", ROOT / "artifacts"))
    labels = Path(os.environ.get("A3_LABELS", run / "class_mapping.json"))
    seed = int(os.environ.get("A3_SEED", "42"))
    plan = read_json(run / "selection.json")
    if plan["smoke"] is not False or plan["pool"] not in ("cls", "mean"):
        raise ValueError("Requires a full-run selection with a supported pooling rule.")
    chosen = [e for e in plan["finals"] if e["model"] == "gmu" and e["seed"] == seed]
    if len(chosen) != 1 or not re.fullmatch("[0-9a-f]{18}", chosen[0]["key"]):
        raise ValueError("Expected exactly one GMU checkpoint for the selected seed.")
    entry = chosen[0]
    where = run / "runs" / entry["key"]
    meta = read_json(where / "metrics.json")
    fs, hs = [
        yaml.safe_load((ROOT / "configs" / f"{k}.yaml").read_text()) for k in ("features", "heads")
    ]
    spec = meta["spec"]
    if (
        meta["run_id"] != plan["run_id"]
        or meta["key"] != entry["key"]
        or meta["checkpoint_sha256"] != entry["checkpoint_sha256"]
        or spec["seed"] != seed
        or spec["model"] != "gmu"
        or spec["pool"] != plan["pool"]
        or any(spec[k] != plan["chosen"]["gmu"][k] for k in ("lr", "dropout"))
        or meta["config_hash"] != digest([fs, hs, spec])
    ):
        raise ValueError("Selection, configs and checkpoint metadata disagree.")
    names = names_from_mapping(read_json(labels), hs["classes"])
    dev = torch.device("cpu")
    cfg = SimpleNamespace(out=run, fs=fs, hs=hs)
    # load_head imports the training package's Head and checks the actual checkpoint digest.
    head, _ = load_head(cfg, entry, dev)
    image, text, tok, transform = build_encoders(cfg, dev)
    return head, image, text, tok, transform, names, plan["pool"], fs


@torch.inference_mode()
def predict(image, title, drop_image, drop_title):
    title = html.unescape(title or "").strip()
    no_image = drop_image or image is None
    no_title = drop_title or not title
    if no_image and no_title:
        raise gr.Error("Provide an image or a title and keep at least one input enabled.")
    head, vision, text, tokenizer, transform, names, pool, fs = runtime()
    device = torch.device("cpu")
    v = t = torch.zeros((1, fs["feature_dim"]), dtype=torch.float32)
    if not no_image:
        v = vision(transform(image.convert("RGB")).unsqueeze(0)).half().float()
    if not no_title:
        cls, mean = encode_titles([title], tokenizer, text, device, fs["max_length"])
        t = (cls if pool == "cls" else mean).half().float()
    missing = "image" if no_image else ("text" if no_title else None)
    logits, _, _, gate = head(v, t, missing=missing)
    probabilities = logits[0].float().softmax(0)
    indices = torch.argsort(probabilities, descending=True, stable=True)[:5].tolist()
    top5 = {names[i]: float(probabilities[i]) for i in indices}
    z = float(gate.mean())
    return top5, z, 1 - z


def interface():
    return gr.Interface(
        fn=predict,
        title="Food category from an image and title",
        description="Keep at least one input enabled. Gates are mean hidden-feature mixing coefficients.",
        inputs=[
            gr.Image(type="pil", label="Dish image"),
            gr.Textbox(label="Recipe or listing title"),
            gr.Checkbox(label="Drop image"),
            gr.Checkbox(label="Drop title"),
        ],
        outputs=[
            gr.Label(num_top_classes=5, label="Top five categories"),
            gr.Number(label="Mean image gate"),
            gr.Number(label="Mean text gate"),
        ],
        flagging_mode="never",
        analytics_enabled=False,
    )


if __name__ == "__main__":
    interface().launch(share=False)
