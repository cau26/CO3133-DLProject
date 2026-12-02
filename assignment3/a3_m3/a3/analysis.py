"""Paired errors, support and conflict, qualitative evidence and compute measurements."""

from io import BytesIO
import os
import textwrap
from time import perf_counter
import numpy as np
import pandas as pd
from PIL import Image
# Notebook kernels export an inline backend that this CLI environment lacks.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, f1_score
from .common import device_for, hardware, read_json, save_csv
from .data import csv
from .evaluate import packed, pred_file
from .features import amp, build_encoders, encode_titles, sync
from .models import FUSIONS
from .train import load_head


def summarize(frame, grouping):
    rows = []
    for name, part in grouping:
        row = dict(group=name, n=len(part), fraction=len(part) / len(frame))
        for model in FUSIONS:
            row[model + "_acc"] = (part[model] == part.label).mean()
        row["gmu_mean_image_gate"] = part.gate.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def render_grid(c, subset, key, classes):
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, subset.iterrows()):
        with Image.open(c.raw / r.image) as im:
            ax.imshow(im.convert("RGB"))
        title = textwrap.shorten(" ".join(r.title.split()), width=52, placeholder="…")
        labels = [
            f"{short} {classes[int(r[k])]}"
            for short, k in (
                ("GT", "label"),
                ("I", "img_mlp"),
                ("T", "txt_mlp"),
                ("Late", "late_avg"),
                ("Cat", "concat_mlp"),
                ("GMU", "gmu"),
            )
        ]
        ax.set_title(
            title
            + "\n"
            + " | ".join(labels[:3])
            + "\n"
            + " | ".join(labels[3:])
            + f"\nz={r.gate:.2f}",
            fontsize=8,
            wrap=True,
        )
    fig.suptitle(f"{key.replace('_', ' ')} • {len(subset)} samples")
    fig.savefig(c.out / "figures" / (key + ".png"), dpi=130)
    plt.close(fig)


def analyze(c, measure=True):
    plan = read_json(c.out / "selection.json")
    source = "smoke_val" if c.smoke else "test"
    split = "val" if c.smoke else "test"
    f = pd.read_csv(
        c.cache / f"ids_{split}.csv", dtype={"id": str, "leakage_group": str}, keep_default_na=False
    )
    classes = csv(c.eda / "splits/train.csv")[["label", "annotation"]].drop_duplicates()
    names = {int(k): v for k, v in classes.itertuples(index=False, name=None)}
    n_classes = c.hs["classes"]
    tables = c.out / "tables"
    figures = c.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for model in ("img_mlp", "txt_mlp", *FUSIONS):
        d = packed(pred_file(c, source, model, 42))
        f[model] = d["top"][:, 0]
        f[model + "_conf"] = d["conf"]
        if model == "gmu":
            f["gate"] = d["gate"]
    img, txt = f.img_mlp == f.label, f.txt_mlp == f.label
    groups = dict(
        both_correct=img & txt, image_only=img & ~txt, text_only=~img & txt, both_wrong=~img & ~txt
    )
    save_csv(tables / "support_conflict.csv", summarize(f, [(k, f[v]) for k, v in groups.items()]))
    conflict = f[(f.img_mlp != f.txt_mlp) & (f.img_mlp_conf > 0.5) & (f.txt_mlp_conf > 0.5)]
    rows = []
    for model in FUSIONS:
        follow_i, follow_t = (
            conflict[model] == conflict.img_mlp,
            conflict[model] == conflict.txt_mlp,
        )
        for k, section in (
            ("all", conflict),
            ("image", conflict[follow_i]),
            ("text", conflict[follow_t]),
            ("neither", conflict[~follow_i & ~follow_t]),
        ):
            rows.append(
                dict(
                    model=model,
                    follow=k,
                    n=len(section),
                    fraction=len(section) / len(conflict) if len(conflict) else None,
                    accuracy=(section[model] == section.label).mean(),
                )
            )
    save_csv(tables / "strong_conflict.csv", pd.DataFrame(rows))
    f["mentions_class"] = [
        a.replace("_", " ").casefold() in t.casefold() for a, t in zip(f.annotation, f.title)
    ]
    f["length_bin"] = pd.cut(
        f.title.str.split().str.len(), [0, 3, 7, 12, np.inf], labels=["1-3", "4-7", "8-12", "13+"]
    )
    subsets = []
    for key in ("mentions_class", "boilerplate", "html_entity", "length_bin"):
        part = summarize(f, f.groupby(key, observed=False))
        subsets.append(part.assign(factor=key))
    save_csv(tables / "subgroups.csv", pd.concat(subsets))
    f1 = f1_score(f.label, f.gmu, labels=np.arange(n_classes), average=None, zero_division=0)
    mat = confusion_matrix(f.label, f.gmu, labels=np.arange(n_classes))
    per_class = pd.DataFrame(
        dict(
            label=np.arange(n_classes),
            annotation=[names[i] for i in range(n_classes)],
            support=mat.sum(1),
            gmu_f1=f1,
        )
    ).sort_values("gmu_f1", ascending=False)
    save_csv(tables / "per_class.csv", per_class)
    present = per_class[per_class.support > 0]
    save_csv(
        tables / "top_bottom_f1.csv",
        pd.concat(
            [
                present.head(10).assign(rank_group="top"),
                present.tail(10).assign(rank_group="bottom"),
            ]
        ),
    )
    off = mat.copy()
    np.fill_diagonal(off, 0)
    pairs = [(names[i], names[j], off[i, j]) for i, j in zip(*np.nonzero(off))]
    pairs = (
        pd.DataFrame(pairs, columns=["true_class", "predicted_class", "count"])
        .sort_values("count", ascending=False)
        .head(20)
    )
    save_csv(tables / "confusion_pairs.csv", pairs)
    chosen = np.argsort(-(off.sum(1) + off.sum(0)))[: min(12, n_classes)]
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    im = ax.imshow(mat[np.ix_(chosen, chosen)], cmap="Blues")
    ax.set(
        xticks=range(len(chosen)),
        yticks=range(len(chosen)),
        xticklabels=[names[i] for i in chosen],
        yticklabels=[names[i] for i in chosen],
        xlabel="Predicted class",
        ylabel="True class",
    )
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(im, ax=ax, label="Samples")
    fig.savefig(figures / "confusion.png", dpi=150)
    plt.close(fig)
    for k, mask in (
        ("support", img & txt),
        ("conflict_corrected", (f.img_mlp != f.txt_mlp) & (f.gmu == f.label) & (~img | ~txt)),
        ("gmu_errors", f.gmu != f.label),
    ):
        part = f[mask].sample(n=min(8, int(mask.sum())), random_state=42)
        save_csv(c.out / "private" / (k + ".csv"), part)
        render_grid(c, part, k, names)
    # Leave the judgments blank; raw inputs and human review remain local.
    err = f[f.gmu != f.label]
    review = err.sample(n=min(50, len(err)), random_state=42).copy()
    review["dup_candidate"] = review.exact_dup | review.near_dup
    folded = {i: n.replace("_", " ").casefold() for i, n in names.items()}
    review["predicted_class_name"] = review.gmu.map(names)
    review["mentions_predicted_class"] = [
        folded[k] in t.casefold() for k, t in zip(review.gmu, review.title)
    ]
    review = review.assign(review_category="", review_notes="")
    sheet = c.out / "private/error_review.csv"
    if not sheet.exists():
        save_csv(sheet, review)
    save_csv(c.out / "private/preds.csv", f)
    # User annotations go in a separate copy, joined to the exact sample.
    returned = c.out / "private/error_review_labeled.csv"
    if returned.exists():
        labels = csv(returned)
        categories = {
            "visual_confusion",
            "uninformative_title",
            "misleading_title",
            "ambiguous_or_noisy_image",
            "duplicate_related",
            "other",
        }
        if (
            labels.id.duplicated().any()
            or set(labels.id) != set(review.id)
            or not labels.review_category.isin(categories).all()
        ):
            raise ValueError(
                "Reviewed CSV must label each sampled ID once using the documented categories"
            )
        tally = (
            labels.review_category.value_counts().rename_axis("category").reset_index(name="count")
        )
        save_csv(
            tables / "human_error_frequency.csv",
            tally.assign(fraction=tally["count"] / len(labels)),
        )
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for e in [
        e
        for e in plan["finals"]
        if e["seed"] == 42 and e["model"] in ("img_mlp", "txt_mlp", "concat_mlp", "gmu")
    ]:
        base = c.out / "runs" / e["key"]
        curve = pd.read_csv(base / "curve.csv")
        best = read_json(base / "metrics.json")["best_epoch"]
        (line,) = ax.plot(curve.epoch, curve.val_macro_f1, label=e["model"])
        ax.scatter([best], curve.loc[curve.epoch == best, "val_macro_f1"], color=line.get_color())
    ax.set(xlabel="Epoch", ylabel="Validation macro-F1")
    ax.legend()
    fig.savefig(figures / "validation_curves.png", dpi=150)
    plt.close(fig)
    if measure:
        benchmark(c, plan, f)


@torch.inference_mode()
def benchmark(c, plan, frame):
    # Load bytes outside the timer. Decode, transform, tokenize, transfer, encode,
    # fuse, and return labels to CPU inside the timer. Excludes disk/network I/O.
    dev = device_for(c)
    devices = [torch.device("cpu")] + ([dev] if dev.type == "cuda" else [])
    sample = frame.sample(n=min(64, len(frame)), random_state=42)
    images = [(c.raw / n).read_bytes() for n in sample.image]
    titles = sample.title.tolist()
    timing = []
    costs = []
    entries = {e["model"]: e for e in plan["finals"] if e["seed"] == 42}
    meta = read_json(c.cache / "extract_meta.json")
    frozen = meta["splits"]["train"]["frozen_params"]
    for name in [*entries, "late_avg"]:
        kinds = ["img_mlp", "txt_mlp"] if name == "late_avg" else [name]
        run_meta = [read_json(c.out / "runs" / entries[k]["key"] / "metrics.json") for k in kinds]
        times = [
            read_json(c.out / "runs" / e["key"] / "metrics.json")
            for e in plan["finals"]
            if e["model"] in kinds
        ]
        use_v, use_t = not name.startswith("txt"), not name.startswith("img")
        costs.append(
            dict(
                model=name,
                encoder_frozen_params=int(use_v) * frozen["image"] + int(use_t) * frozen["text"],
                head_params=sum(r["trainable_params"] for r in run_meta),
                checkpoint_bytes=sum(r["checkpoint_bytes"] for r in run_meta),
                mean_fit_seconds=0.0
                if name == "late_avg"
                else np.mean([r["seconds"] for r in times]),
                peak_fit_gpu_bytes=max(
                    (r["peak_gpu_bytes"] for r in times if r["peak_gpu_bytes"] is not None),
                    default=None,
                ),
                reused_heads=name == "late_avg",
                cache_bytes=meta["cache_bytes"],
                **{f"extract_{s}_seconds": r["seconds"] for s, r in meta["splits"].items()},
            )
        )
    for device in devices:
        im, tx, tok, tr = build_encoders(c, torch.device("cpu"))
        for name in [*entries, "late_avg"]:
            kinds = ["img_mlp", "txt_mlp"] if name == "late_avg" else [name]
            models = [load_head(c, entries[k], device)[0] for k in kinds]
            use_v, use_t = not name.startswith("txt"), not name.startswith("img")
            im.to(device if use_v else "cpu")
            tx.to(device if use_t else "cpu")
            for size in [1, 64] if device.type == "cuda" else [1]:
                data = [images[i % len(images)] for i in range(size)]
                text = [titles[i % len(titles)] for i in range(size)]

                def pipeline():
                    blank = torch.zeros(size, c.fs["feature_dim"], device=device)
                    with amp(device):
                        v, t = blank, blank
                        if use_v:
                            tensors = []
                            for raw in data:
                                with Image.open(BytesIO(raw)) as pic:
                                    tensors.append(tr(pic.convert("RGB")))
                            v = im(torch.stack(tensors).to(device))
                        if use_t:
                            cls, mean = encode_titles(text, tok, tx, device, c.fs["max_length"])
                            t = cls if plan["pool"] == "cls" else mean
                        ps = [m(v, t)[0].float().softmax(1) for m in models]
                        return torch.stack(ps).mean(0).argmax(1).cpu()

                repeats = 2 if c.smoke else 20
                for _ in range(1 if c.smoke else 3):
                    pipeline()
                sync(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                ms = []
                for _ in range(repeats):
                    start = perf_counter()
                    pipeline()
                    sync(device)
                    ms.append((perf_counter() - start) * 1000)
                timing.append(
                    dict(
                        model=name,
                        device=hardware(device),
                        device_type=device.type,
                        batch=size,
                        repetitions=repeats,
                        threads=torch.get_num_threads(),
                        median_ms=np.median(ms),
                        p95_ms=np.percentile(ms, 95),
                        median_ms_per_item=np.median(ms) / size,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda"
                        else None,
                    )
                )
    cost = pd.DataFrame(costs)
    latency = pd.DataFrame(timing)
    save_csv(c.out / "tables/compute_cost.csv", cost)
    save_csv(c.out / "tables/latency.csv", latency)
    metrics = pd.read_csv(c.out / "tables/metrics_by_seed.csv")
    scores = (
        metrics[metrics.split.eq("val") & metrics.condition.eq("paired")]
        .groupby("model")
        .macro_f1.mean()
    )
    view = latency[(latency.device_type == dev.type) & (latency.batch == 1)].merge(cost, on="model")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    params = (view.head_params + view.encoder_frozen_params) / 1e6
    ax.scatter(view.median_ms, view.model.map(scores), s=params * 2, alpha=0.5)
    for r in view.itertuples():
        ax.annotate(r.model, (r.median_ms, scores[r.model]), fontsize=7)
    ax.set(
        xlabel=f"Median end-to-end batch-1 latency (ms, {hardware(dev)})",
        ylabel="Validation macro-F1",
        title="Marker area scales with total active model parameters",
    )
    fig.savefig(c.out / "figures/f1_latency_params.png", dpi=150)
    plt.close(fig)
