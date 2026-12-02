"""Experiment paths, fingerprints and atomic artifact publication."""

from __future__ import annotations
import hashlib
import importlib.metadata as md
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import yaml

BASE = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
COUNTS = dict(train=52068, val=13017, test=21683)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def publish(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="a3-partial-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        writer(tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def save_json(path, obj):
    publish(
        path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    )


def save_csv(path, frame):
    publish(path, lambda p: frame.to_csv(p, index=False))


def copy_file(src, dst):
    publish(dst, lambda tmp: shutil.copyfile(src, tmp))


def versions():
    deps = [
        "torch",
        "torchvision",
        "transformers",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "Pillow",
        "huggingface-hub",
        "tokenizers",
        "safetensors",
    ]
    result = {}
    for dep in deps:
        try:
            result[dep] = md.version(dep)
        except md.PackageNotFoundError:
            result[dep] = None
    return result


def context(args):
    repo = Path(args.repo).resolve()
    eda = repo / "assignment3/a3_m1/outputs/a3_eda"
    fs, hs = [
        yaml.safe_load((BASE / "configs" / f"{k}.yaml").read_text()) for k in ("features", "heads")
    ]
    splits = {s: file_hash(eda / "splits" / f"{s}.csv") for s in SPLITS}
    tables = {
        t: file_hash(eda / "tables" / f"{t}.csv")
        for t in ("exact_duplicate_images", "near_duplicate_candidates")
    }
    code = {
        p.name: file_hash(p)
        for p in [*(BASE / "a3").glob("*.py"), BASE / "run_a3.py", BASE / "requirements-a3.txt"]
    }
    deps = versions()
    mode = "smoke" if args.smoke else "full"
    backend = device_for(args).type
    cache_key = digest(
        [fs, splits, tables, mode, backend, code["data.py"], code["features.py"], deps]
    )[:20]
    # Plot or prose edits must not schedule another official-test pass.
    experiment_code = {k: v for k, v in code.items() if k not in ("analysis.py", "report.py")}
    run_id = mode + "-" + digest([cache_key, hs, experiment_code])[:20]
    git = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    commit = git.stdout.strip() if git.returncode == 0 else None
    recorded = repo / ".a3-source-commit"
    if commit is None and recorded.is_file():
        commit = recorded.read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            raise ValueError("Invalid exported Git commit")
    state = Path(args.state).resolve()
    work = Path(args.work).resolve()
    return SimpleNamespace(
        repo=repo,
        eda=eda,
        fs=fs,
        hs=hs,
        smoke=args.smoke,
        work=work,
        raw=work / "UPMC-Food-101",
        prep=work / "prepared" / cache_key,
        cache=state / "cache" / mode / cache_key,
        out=state / "outputs" / run_id,
        archive=args.archive,
        signature=cache_key,
        run_id=run_id,
        split_hash=splits,
        tables_hash=tables,
        code_hash=digest(code),
        commit=commit,
        deps=deps,
        device=args.device,
    )


def device_for(c):
    import torch

    if c.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(c.device)


def hardware(dev):
    import torch

    return torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
