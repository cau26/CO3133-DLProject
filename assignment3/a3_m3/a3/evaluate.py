"""Locked evaluation on validation, official test and its duplicate-filtered subset."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .common import device_for, digest, file_hash, hardware, publish, read_json, save_csv, save_json
from .features import read_cache, require_cache
from .models import FUSIONS
from .train import infer, load_head, macro

NORMAL = "paired"


def pred_file(c, source, model, seed, condition=NORMAL):
    return c.out / "predictions" / source / f"{model}_{seed}_{condition}.npz"


def packed(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_pred(path, probs, gates, retain=False):
    # Stable tie order for top-1 and top-5.
    top = np.argsort(-probs, axis=1, kind="stable")[:, :5]
    dist = dict(top=top.astype(np.int16), conf=probs.max(1).astype(np.float32))
    if gates is not None:
        dist["gate"] = gates.astype(np.float32)
    if retain:
        dist["probs"] = probs.astype(np.float32)

    def write(tmp):
        with tmp.open("wb") as f:
            np.savez_compressed(f, **dist)

    publish(path, write)


def score(y, top, classes):
    if not len(y):
        return dict(n=0, top1=None, top5=None, macro_f1=None)
    return dict(
        n=len(y),
        top1=float((y == top[:, 0]).mean()),
        top5=float((y[:, None] == top).any(1).mean()),
        macro_f1=macro(y, top[:, 0], classes),
    )


def paired_stats(y, a, b, classes, reps):
    # Direction is candidate minus reference. Identical sampled indices for both models.
    a_only = int(((a == y) & (b != y)).sum())
    b_only = int(((b == y) & (a != y)).sum())
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    rng = np.random.default_rng(42)
    vals = np.empty((reps, 3))
    for i in range(reps):
        ix = rng.integers(len(y), size=len(y))
        fa, fb = macro(y[ix], a[ix], classes), macro(y[ix], b[ix], classes)
        vals[i] = [fa, fb, fa - fb]
    lo, hi = np.quantile(vals, [0.025, 0.975], axis=0)
    return dict(
        n=len(y),
        candidate_only_correct=a_only,
        reference_only_correct=b_only,
        mcnemar_exact_p=float(p),
        candidate_f1_ci_low=lo[0],
        candidate_f1_ci_high=hi[0],
        reference_f1_ci_low=lo[1],
        reference_f1_ci_high=hi[1],
        delta_f1=macro(y, a, classes) - macro(y, b, classes),
        delta_ci_low=lo[2],
        delta_ci_high=hi[2],
        bootstrap_reps=reps,
    )


def evaluate(c):
    dev = device_for(c)
    plan = read_json(c.out / "selection.json")
    eval_source = "smoke_val" if c.smoke else "test"
    lock = dict(plan_sha256=digest(plan), run_id=c.run_id, official_test=not c.smoke)
    lockfile = c.out / "evaluation_lock.json"
    if lockfile.exists() and read_json(lockfile) != lock:
        raise RuntimeError("Evaluation lock and selection disagree")
    require_cache(c, ("val",) if c.smoke else ("val", "test"))
    save_json(lockfile, lock)
    rows = []
    for source in ("val", eval_source):
        # Exercise only validation rows during a smoke test.
        src = "val" if source == "smoke_val" else source
        data = read_cache(c, src, plan["pool"], dev)
        y = data[2].cpu().numpy()
        frame = data[3]
        for seed in plan["seeds"]:
            entries = [x for x in plan["finals"] if x["seed"] == seed]
            for item in [*entries, dict(model="late_avg", seed=seed)]:
                name = item["model"]
                conditions = [NORMAL]
                if source == eval_source and name in ("concat_mlp", "gmu"):
                    conditions.extend(("image", "text"))
                head = None
                for cond in conditions:
                    path = pred_file(c, source, name, seed, cond)
                    if not path.exists():
                        if name == "late_avg":
                            a, b = [
                                packed(pred_file(c, source, k, seed))["probs"]
                                for k in ("img_mlp", "txt_mlp")
                            ]
                            alpha = plan["late_alpha"]
                            save_pred(path, alpha * a + (1 - alpha) * b, None)
                        else:
                            if head is None:
                                head, _ = load_head(c, item, dev)
                            probs, gates = infer(
                                head, data, dev, missing=None if cond == NORMAL else cond
                            )
                            save_pred(path, probs, gates, name in ("img_mlp", "txt_mlp"))
                    pred = packed(path)
                    masks = {source: np.ones(len(y), dtype=bool)}
                    if source == "test":
                        masks["clean_test"] = frame.clean.to_numpy(dtype=bool)
                    for split, mask in masks.items():
                        rows.append(
                            dict(
                                model=name,
                                seed=seed,
                                split=split,
                                condition=cond,
                                **score(y[mask], pred["top"][mask], c.hs["classes"]),
                            )
                        )
    metrics = pd.DataFrame(rows)
    save_csv(c.out / "tables/metrics_by_seed.csv", metrics)
    # Select both comparison families on validation, averaged across the predeclared seeds.
    v = (
        metrics[(metrics.split == "val") & (metrics.condition == NORMAL)]
        .groupby("model")
        .macro_f1.mean()
    )
    best_uni = v.loc[["img_linear", "img_mlp", "txt_linear", "txt_mlp"]].idxmax()
    best_fusion = v.loc[list(FUSIONS)].idxmax()
    records = []
    for first, second in dict.fromkeys([("gmu", "concat_mlp"), (best_fusion, best_uni)]):
        a, b = [packed(pred_file(c, eval_source, m, 42))["top"][:, 0] for m in (first, second)]
        records.append(
            dict(
                source=eval_source,
                candidate=first,
                reference=second,
                seed=42,
                **paired_stats(y, a, b, c.hs["classes"], 20 if c.smoke else c.hs["bootstrap"]),
            )
        )
    save_csv(c.out / "tables/significance.csv", pd.DataFrame(records))
    save_json(
        c.out / "evaluation_metrics.json",
        dict(
            **lock,
            git_commit=c.commit,
            split_sha256=c.split_hash,
            config_hash=digest([c.fs, c.hs, plan]),
            gpu=hardware(dev),
            versions=c.deps,
            seeds=plan["seeds"],
            best_fusion=best_fusion,
            best_unimodal=best_uni,
            table_sha256=file_hash(c.out / "tables/metrics_by_seed.csv"),
        ),
    )
    print(c.out / "tables/metrics_by_seed.csv", flush=True)
