"""Validate the fixed M1 split and join titles using the official split and ID."""

import html
import re
from pathlib import Path, PurePosixPath
import shutil
import zipfile
import pandas as pd
from .common import COUNTS, SPLITS, file_hash, publish, save_csv, save_json

ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")


def csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def split_frames(eda, counts=COUNTS, classes=101):
    frames = {}
    for split in SPLITS:
        f = csv(eda / "splits" / f"{split}.csv")
        columns = ["id", "annotation", "label", "leakage_group"]
        f = f[columns].copy()
        if len(f) != counts[split] or f.eq("").any().any() or f.id.duplicated().any():
            raise ValueError(f"Invalid row count, blank field or duplicate ID in {split}")
        f["label"] = pd.to_numeric(f.label, errors="raise").astype("int64")
        if not f.label.between(0, classes - 1).all():
            raise ValueError(f"Invalid label in {split}")
        for col in ("id", "annotation"):
            if f[col].str.contains(r"[/\\]").any() or f[col].isin([".", ".."]).any():
                raise ValueError(f"Unexpected path component in {split}/{col}")
        f["official_split"] = "test" if split == "test" else "train"
        frames[split] = f
    for col in ("id", "leakage_group"):
        if set(frames["train"][col]) & set(frames["val"][col]):
            raise ValueError(f"Train/val overlap: {col}")
    mapping = pd.concat(frames.values())[["annotation", "label"]].drop_duplicates()
    if (
        len(mapping) != classes
        or mapping.label.nunique() != classes
        or mapping.annotation.nunique() != classes
    ):
        raise ValueError("M1 labels must define a one-to-one class mapping")
    return frames


def duplicate_ids(eda, frames):
    exact = csv(eda / "tables/exact_duplicate_images.csv")
    near = csv(eda / "tables/near_duplicate_candidates.csv")
    train_hash = set(exact.loc[exact.official_split == "train", "sha256"])
    matched = exact[(exact.official_split == "test") & exact.sha256.isin(train_hash)]
    official_train = exact[exact.official_split == "train"]
    sha = [
        set(official_train.loc[official_train.id.isin(frames[s].id), "sha256"])
        for s in ("train", "val")
    ]
    if sha[0] & sha[1]:
        raise ValueError("Train/val exact SHA overlap")
    near = near[pd.to_numeric(near.dhash_dist, errors="raise") <= 3]
    ids = set()
    for a, b in (("a", "b"), ("b", "a")):
        cross = (near[f"split_{a}"] == "test") & (near[f"split_{b}"] == "train")
        ids.update(near.loc[cross, f"id_{a}"])
    return set(matched.id), ids


def pair(split, metadata):
    m = metadata.copy()
    # The public CSVs and the M1 CSVs may use different names for the image ID.
    if "id" not in m:
        key = next((k for k in ("image", "image_id", "filename", "image_name") if k in m), None)
        if key is None:
            raise ValueError(f"Missing image ID in official columns {list(m)}")
        m = m.rename(columns={key: "id"})
    m["id"] = m.id.str.replace("\\", "/", regex=False).str.split("/").str[-1]
    cols = ["official_split", "id", "text"]
    if "annotation" in m:
        m = m.rename(columns={"annotation": "official_annotation"})
        cols.append("official_annotation")
    merged = split.merge(
        m[cols],
        how="left",
        on=["official_split", "id"],
        validate="one_to_one",
        sort=False,
        indicator=True,
    )
    if len(merged) != len(split) or not merged["_merge"].eq("both").all():
        raise ValueError("Official metadata does not cover every M1 pair")
    if "official_annotation" in merged:
        if not merged.annotation.eq(merged.official_annotation).all():
            raise ValueError("Official category disagrees with the M1 split")
        merged = merged.drop(columns="official_annotation")
    merged = merged.drop(columns="_merge")
    merged["raw_title"] = merged.pop("text")
    merged["title"] = merged.raw_title.map(lambda x: html.unescape(x).strip())
    if not merged.title.str.len().gt(0).all():
        raise ValueError("Empty title after HTML decoding")
    merged["html_entity"] = merged.raw_title.str.contains(ENTITY)
    merged["image"] = "images/" + merged.official_split + "/" + merged.annotation + "/" + merged.id
    return merged


def unpack_member(z, target, name):
    member = "UPMC-Food-101/" + name
    info = z.getinfo(member)
    path = target / PurePosixPath(name)
    if not path.is_file() or path.stat().st_size != info.file_size:

        def unpack(tmp):
            with z.open(info) as src, tmp.open("wb") as dest:
                shutil.copyfileobj(src, dest)

        publish(path, unpack)


def prepare(c):
    frames = split_frames(c.eda)
    exact, near = duplicate_ids(c.eda, frames)
    if not (exact | near).issubset(set(frames["test"].id)):
        raise ValueError("Cross-split duplicate table references unknown test IDs")
    if c.archive:
        archive = Path(c.archive).expanduser().resolve()
    else:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(
            c.fs["dataset"], c.fs["archive"], repo_type="dataset", revision=c.fs["dataset_revision"]
        )
    archive = Path(archive)
    if archive.stat().st_size != c.fs["archive_bytes"]:
        raise ValueError("Dataset archive size differs from the pinned snapshot")
    if c.archive and file_hash(archive) != c.fs["archive_sha256"]:
        raise ValueError("Local dataset archive SHA-256 differs from the pinned snapshot")
    with zipfile.ZipFile(archive) as z:
        meta = []
        for official in ("train", "test"):
            unpack_member(z, c.raw, official + ".csv")
            meta.append(csv(c.raw / (official + ".csv")).assign(official_split=official))
        metadata = pd.concat(meta, ignore_index=True)
        for split in SPLITS:
            frames[split] = pair(frames[split], metadata)
        # Freeze title frequencies on the training partition before smoke sampling.
        freq = frames["train"].title.str.casefold().value_counts()
        counts = {}
        for split, f in frames.items():
            f["boilerplate"] = f.title.str.casefold().map(freq).fillna(0).ge(
                5
            ) | f.title.str.strip().eq("#NAME?")
            f["exact_dup"] = f.official_split.eq("test") & f.id.isin(exact)
            f["near_dup"] = f.official_split.eq("test") & f.id.isin(near)
            f["clean"] = ~(f.exact_dup | f.near_dup)
            if c.smoke:
                f = f.sample(n=min(c.fs["smoke_rows"], len(f)), random_state=42).sort_index()
            for name in f.image:
                unpack_member(z, c.raw, name)
            path = c.prep / (split + ".csv")
            save_csv(path, f)
            counts[split] = {
                "rows": len(f),
                "clean_rows": int(f.clean.sum()),
                "manifest_sha256": file_hash(path),
            }
    save_json(
        c.prep / "prepare.json",
        {
            "mode": "smoke" if c.smoke else "full",
            "splits": counts,
            "split_sha256": c.split_hash,
            "duplicate_tables_sha256": c.tables_hash,
            "signature": c.signature,
        },
    )
    print("Prepared:", {s: v["rows"] for s, v in counts.items()}, flush=True)


def manifest(c, split):
    f = pd.read_csv(
        c.prep / (split + ".csv"),
        dtype={"id": str, "annotation": str, "leakage_group": str},
        keep_default_na=False,
    )
    return f
