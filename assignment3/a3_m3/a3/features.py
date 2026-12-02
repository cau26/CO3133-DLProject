"""Frozen encoders, ordered fp16 caches and per-split integrity receipts."""

from contextlib import nullcontext
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .common import (
    SPLITS,
    copy_file,
    device_for,
    file_hash,
    hardware,
    read_json,
    save_csv,
    save_json,
)
from .data import manifest

ARRAYS = ("img", "txt_cls", "txt_mean")


def amp(dev):
    return (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if dev.type == "cuda"
        else nullcontext()
    )


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def build_encoders(c, dev):
    from torchvision import transforms as T
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    from transformers import AutoModel, AutoTokenizer

    image = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    image.classifier[-1] = nn.Identity()
    opts = dict(revision=c.fs["text_revision"])
    tokenizer = AutoTokenizer.from_pretrained(c.fs["text"], **opts)
    text = AutoModel.from_pretrained(c.fs["text"], **opts)
    transform = T.Compose(
        [
            T.Resize(c.fs["resize"], interpolation=T.InterpolationMode.BILINEAR, antialias=True),
            T.CenterCrop(c.fs["crop"]),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    for encoder in (image, text):
        encoder.requires_grad_(False).to(dev).eval()
    return image, text, tokenizer, transform


def encode_titles(titles, tokenizer, encoder, dev, length):
    tokens = tokenizer(
        list(titles), padding=True, truncation=True, max_length=length, return_tensors="pt"
    ).to(dev)
    hidden = encoder(**tokens).last_hidden_state
    mask = tokens.attention_mask.unsqueeze(-1)
    mean = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
    return hidden[:, 0], mean


class Pairs(Dataset):
    def __init__(self, frame, raw, transform):
        self.paths = [raw / name for name in frame.image]
        self.titles = frame.title.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB")), self.titles[i]


def validate_cache(c, split):
    receipt = c.cache / (split + ".json")
    if not receipt.exists():
        return False
    meta = read_json(receipt)
    if meta["signature"] != c.signature:
        return False
    expected = {f"{a}_{split}.npy" for a in ARRAYS} | {f"ids_{split}.csv"}
    if set(meta["files"]) != expected:
        return False
    for name, checksum in meta["files"].items():
        path = c.cache / name
        if not path.is_file() or file_hash(path) != checksum:
            return False
        if path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.shape != (meta["rows"], c.fs["feature_dim"]) or arr.dtype != np.float16:
                return False
    return True


def require_cache(c, splits):
    for s in splits:
        if not validate_cache(c, s):
            raise RuntimeError(f"Missing or damaged {s} cache. Run prepare, then extract.")


@torch.inference_mode()
def extract(c):
    dev = device_for(c)
    pending = [s for s in SPLITS if not validate_cache(c, s)]
    if pending:
        ready = read_json(c.prep / "prepare.json")
        if ready["signature"] != c.signature:
            raise ValueError("Preparation fingerprint mismatch")
        img, txt, tok, transform = build_encoders(c, dev)
        for s in pending:
            frame = manifest(c, s)
            if file_hash(c.prep / (s + ".csv")) != ready["splits"][s]["manifest_sha256"]:
                raise ValueError(f"Prepared manifest has changed: {s}")
            workers = 0 if c.smoke else c.fs["workers"]
            batch = min(32, c.fs["batch"]) if c.smoke else c.fs["batch"]
            loader = DataLoader(
                Pairs(frame, c.raw, transform),
                batch_size=batch,
                shuffle=False,
                num_workers=workers,
                pin_memory=dev.type == "cuda",
                **({"prefetch_factor": 1} if workers else {}),
            )
            with tempfile.TemporaryDirectory(dir=c.work) as tmp:
                tmp = Path(tmp)
                local = [tmp / f"{a}_{s}.npy" for a in ARRAYS]
                maps = [
                    np.lib.format.open_memmap(
                        p, mode="w+", dtype=np.float16, shape=(len(frame), c.fs["feature_dim"])
                    )
                    for p in local
                ]
                sync(dev)
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                start = perf_counter()
                row = 0
                for images, titles in loader:
                    with amp(dev):
                        vectors = (
                            img(images.to(dev, non_blocking=True)),
                            *encode_titles(titles, tok, txt, dev, c.fs["max_length"]),
                        )
                    end = row + len(titles)
                    for arr, tensor in zip(maps, vectors):
                        block = tensor.to(dtype=torch.float16, device="cpu").numpy()
                        if not np.isfinite(block).all() or block.shape != arr[row:end].shape:
                            raise ValueError(f"Invalid encoder output in {s}, starting at {row}")
                        arr[row:end] = block
                    row = end
                sync(dev)
                seconds = perf_counter() - start
                if row != len(frame):
                    raise ValueError(f"Incomplete extraction for {s}")
                for arr in maps:
                    arr.flush()
                idfile = tmp / f"ids_{s}.csv"
                save_csv(idfile, frame)
                files = {}
                for path in [*local, idfile]:
                    files[path.name] = file_hash(path)
                    copy_file(path, c.cache / path.name)
                save_json(
                    c.cache / (s + ".json"),
                    dict(
                        signature=c.signature,
                        rows=row,
                        files=files,
                        shape=[row, c.fs["feature_dim"]],
                        dtype="float16",
                        nonfinite_values=0,
                        seconds=seconds,
                        device=hardware(dev),
                        compute_precision="fp16_autocast" if dev.type == "cuda" else "fp32",
                        batch=batch,
                        workers=workers,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated(dev)
                        if dev.type == "cuda"
                        else None,
                        frozen_params={
                            "image": sum(p.numel() for p in img.parameters()),
                            "text": sum(p.numel() for p in txt.parameters()),
                        },
                    ),
                )
                print(f"Extracted {s}: {row} pairs in {seconds:.1f}s", flush=True)
    splits = {s: read_json(c.cache / (s + ".json")) for s in SPLITS}
    save_json(
        c.cache / "extract_meta.json",
        dict(
            signature=c.signature,
            run_id=c.run_id,
            versions=c.deps,
            git_commit=c.commit,
            split_sha256=c.split_hash,
            duplicate_tables_sha256=c.tables_hash,
            config=c.fs,
            splits=splits,
            feature_bytes=sum(p.stat().st_size for p in c.cache.glob("*.npy")),
            cache_bytes=sum(
                (c.cache / n).stat().st_size for m in splits.values() for n in m["files"]
            ),
        ),
    )
    print(c.cache / "extract_meta.json", flush=True)


def read_cache(c, split, pool, dev):
    def tensor(key):
        return torch.from_numpy(np.load(c.cache / f"{key}_{split}.npy", allow_pickle=False)).to(dev)

    frame = pd.read_csv(
        c.cache / f"ids_{split}.csv", dtype={"id": str, "leakage_group": str}, keep_default_na=False
    )
    return (
        tensor("img"),
        tensor("txt_" + pool),
        torch.as_tensor(frame.label.to_numpy(), device=dev),
        frame,
    )
