from pathlib import Path
import os
import pandas as pd
import pytest
from a3.common import BASE, COUNTS
from a3.data import duplicate_ids, pair, split_frames


def test_official_split_composite_join():
    f = pd.DataFrame(
        {"official_split": ["train", "test"], "id": ["same", "same"], "annotation": ["pie", "pie"]}
    )
    m = f.assign(text=[" A &amp; B ", "second"])
    out = pair(f, m)
    assert list(out.title) == ["A & B", "second"] and list(out.html_entity) == [True, False]
    with pytest.raises(ValueError):
        pair(f, m.iloc[:1])
    with pytest.raises(ValueError):
        pair(f, m.assign(text=" "))
    with pytest.raises(ValueError):
        pair(f, m.assign(annotation="other"))


def synthetic_eda(tmp_path):
    (tmp_path / "splits").mkdir()
    (tmp_path / "tables").mkdir()
    for split, ids in {"train": ["a", "b"], "val": ["c", "d"], "test": ["a", "e"]}.items():
        pd.DataFrame(
            dict(
                id=ids,
                annotation=["pie", "eggs"],
                label=[0, 1],
                leakage_group=[split + i for i in ids],
            )
        ).to_csv(tmp_path / "splits" / (split + ".csv"), index=False)
    pd.DataFrame(
        [["x", "train", "a"], ["x", "test", "a"]], columns=["sha256", "official_split", "id"]
    ).to_csv(tmp_path / "tables/exact_duplicate_images.csv", index=False)
    pd.DataFrame(
        [["b", "train", "e", "test", 3], ["a", "test", "c", "train", 4]],
        columns=["id_a", "split_a", "id_b", "split_b", "dhash_dist"],
    ).to_csv(tmp_path / "tables/near_duplicate_candidates.csv", index=False)
    return tmp_path


def test_duplicate_filter_and_sha_guard(tmp_path):
    eda = synthetic_eda(tmp_path)
    frames = split_frames(eda, dict.fromkeys(("train", "val", "test"), 2), 2)
    assert duplicate_ids(eda, frames) == ({"a"}, {"e"})
    p = eda / "tables/exact_duplicate_images.csv"
    m = pd.read_csv(p)
    pd.concat([m, m.iloc[:1].assign(id="c")]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="SHA overlap"):
        duplicate_ids(eda, frames)


def test_original_m1_manifests():
    root = Path(os.environ.get("A3_REPO", BASE.parents[1]))
    eda = root / "assignment3/a3_m1/outputs/a3_eda"
    if not eda.exists():
        pytest.skip("Original M1 manifests require the project checkout")
    frames = split_frames(eda)
    assert {k: len(f) for k, f in frames.items()} == COUNTS
    exact, near = duplicate_ids(eda, frames)
    assert (exact | near) <= set(frames["test"].id)
