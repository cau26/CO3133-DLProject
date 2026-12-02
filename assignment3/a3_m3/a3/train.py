"""Validation-only search, checkpoint selection and a frozen evaluation plan."""

from functools import lru_cache
from itertools import product
import math
import random
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from .common import device_for, digest, file_hash, hardware, publish, read_json, save_csv, save_json
from .features import amp, read_cache, require_cache, sync
from .models import ABLATIONS, MAIN, Head


def macro(y, pred, classes):
    tp = np.bincount(y[y == pred], minlength=classes)
    denom = np.bincount(y, minlength=classes) + np.bincount(pred, minlength=classes)
    return float(np.divide(2 * tp, denom, out=np.zeros(classes), where=denom != 0).mean())


def make_head(c, spec, dev):
    return Head(
        spec["model"],
        c.fs["feature_dim"],
        c.hs["hidden"],
        c.hs["classes"],
        spec["dropout"],
        c.hs["modality_dropout"],
    ).to(dev)


@torch.inference_mode()
def infer(model, data, dev, batch=512, missing=None):
    model.eval()
    v, t = data[:2]
    probs, gates = [], []
    for start in range(0, len(v), batch):
        sl = slice(start, start + batch)
        with amp(dev):
            logits, _, _, z = model(v[sl], t[sl], missing=missing)
        probs.append(logits.float().softmax(1).cpu().numpy())
        if z is not None:
            gates.append(z.float().mean(1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(gates) if gates else None


def fit(c, spec, train_data, val_data, dev):
    key = digest(spec)[:18]
    folder = c.out / "runs" / key
    receipt = folder / "metrics.json"
    checkpoint = folder / "best.pt"
    if receipt.exists() and checkpoint.exists():
        old = read_json(receipt)
        if (
            old["spec"] == spec
            and old["checkpoint_sha256"] == file_hash(checkpoint)
            and (folder / "curve.csv").exists()
        ):
            return old
    seed = spec["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = make_head(c, spec, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=c.hs["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=c.hs["label_smoothing"])
    epochs = 1 if c.smoke else c.hs["epochs"]
    batch = min(64, c.hs["batch"]) if c.smoke else c.hs["batch"]
    v, t, y = train_data[:3]
    y_val = val_data[2].cpu().numpy()
    steps = math.ceil(len(y) / batch)
    warm = steps * c.hs["warmup_epochs"]
    total = epochs * steps

    def lr_factor(k):
        if k < warm:
            return (k + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm - 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    curves = []
    best = -1.0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    sync(dev)
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=dev)
        correct = torch.zeros((), device=dev)
        for idx in torch.randperm(len(y), device=dev).split(batch):
            opt.zero_grad(set_to_none=True)
            with amp(dev):
                logits, vi, ti, _ = model(v[idx], t[idx])
                loss = criterion(logits, y[idx])
                if vi is not None and spec["model"] != "gmu_no_aux":
                    loss = loss + c.hs["aux_weight"] * (
                        criterion(vi, y[idx]) + criterion(ti, y[idx])
                    )
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            loss_sum += loss.detach() * len(idx)
            correct += (logits.argmax(1) == y[idx]).sum()
        probs, _ = infer(model, val_data, dev, batch)
        f1 = macro(y_val, probs.argmax(1), c.hs["classes"])
        curves.append(
            dict(
                epoch=epoch,
                train_loss=float(loss_sum) / len(y),
                train_top1=float(correct) / len(y),
                val_macro_f1=f1,
                val_top1=float((y_val == probs.argmax(1)).mean()),
                lr=opt.param_groups[0]["lr"],
            )
        )
        if f1 > best:
            best, best_epoch = f1, epoch
            publish(checkpoint, lambda p: torch.save(model.state_dict(), p))
        elif epoch - best_epoch >= c.hs["patience"]:
            break
    sync(dev)
    record = dict(
        key=key,
        run_id=c.run_id,
        spec=spec,
        seed=seed,
        git_commit=c.commit,
        split_sha256=c.split_hash,
        config_hash=digest([c.fs, c.hs, spec]),
        code_sha256=c.code_hash,
        cache_signature=c.signature,
        gpu=hardware(dev),
        versions=c.deps,
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        seconds=perf_counter() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None,
        best_epoch=best_epoch,
        val_macro_f1=best,
        checkpoint_sha256=file_hash(checkpoint),
        checkpoint_bytes=checkpoint.stat().st_size,
    )
    save_csv(folder / "curve.csv", pd.DataFrame(curves))
    save_json(receipt, record)
    print(
        f"{spec['model']} seed {seed} pool {spec['pool']} best val macro-F1 {best:.4f}", flush=True
    )
    return record


def train(c):
    require_cache(c, ("train", "val"))
    dev = device_for(c)
    seeds = [42] if c.smoke else c.hs["seeds"]

    @lru_cache(maxsize=4)
    def data(split, pool):
        return read_cache(c, split, pool, dev)

    def run(kind, pool, seed, lr=None, dropout=None):
        spec = dict(
            model=kind,
            pool=pool,
            seed=seed,
            lr=lr if lr is not None else c.hs["lr"],
            dropout=dropout if dropout is not None else c.hs["dropout"],
        )
        return fit(c, spec, data("train", pool), data("val", pool), dev)

    pools = [run("txt_mlp", p, s) for p in ("cls", "mean") for s in seeds]
    pool_grid = pd.DataFrame(
        [dict(**r["spec"], val_macro_f1=r["val_macro_f1"], key=r["key"]) for r in pools]
    )
    pool = pool_grid.groupby("pool").val_macro_f1.mean().idxmax()
    save_csv(c.out / "tables/a5_pool_val.csv", pool_grid)
    chosen, grid = {}, []
    for model in ("concat_mlp", "gmu"):
        lrs = c.hs["grid_lr"][:1] if c.smoke else c.hs["grid_lr"]
        drops = c.hs["grid_dropout"][:1] if c.smoke else c.hs["grid_dropout"]
        trials = [run(model, pool, 42, lr, drop) for lr, drop in product(lrs, drops)]
        grid.extend(dict(**r["spec"], val_macro_f1=r["val_macro_f1"], key=r["key"]) for r in trials)
        spec = max(trials, key=lambda r: r["val_macro_f1"])["spec"]
        chosen[model] = dict(lr=spec["lr"], dropout=spec["dropout"])
    save_csv(c.out / "tables/hparam_grid.csv", pd.DataFrame(grid))
    finals = []
    for model in (*MAIN, *ABLATIONS):
        params = chosen.get("gmu" if model in ABLATIONS else model, {})
        for seed in seeds:
            r = run(model, pool, seed, **params)
            finals.append(
                dict(
                    model=model,
                    seed=seed,
                    key=r["key"],
                    checkpoint_sha256=r["checkpoint_sha256"],
                    val_macro_f1=r["val_macro_f1"],
                )
            )
    plan = dict(
        run_id=c.run_id,
        seeds=seeds,
        pool=pool,
        chosen=chosen,
        finals=finals,
        late_alpha=0.5,
        selection_metric="validation macro-F1",
        smoke=c.smoke,
    )
    target = c.out / "selection.json"
    if target.exists() and read_json(target) != plan and (c.out / "evaluation_lock.json").exists():
        raise RuntimeError("The evaluation plan is locked. Recover its selected checkpoints.")
    save_json(target, plan)
    print(target, flush=True)


def load_head(c, entry, dev):
    where = c.out / "runs" / entry["key"]
    meta = read_json(where / "metrics.json")
    if file_hash(where / "best.pt") != entry["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed: {entry['key']}")
    model = make_head(c, meta["spec"], dev)
    model.load_state_dict(torch.load(where / "best.pt", map_location=dev, weights_only=True))
    return model.eval(), meta
