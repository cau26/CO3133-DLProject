import numpy as np
import pytest
import torch
from a3.evaluate import paired_stats, score
from a3.models import ABLATIONS, MAIN, Head, modality_masks


@pytest.mark.parametrize("kind", (*MAIN, *ABLATIONS))
def test_forward_and_gradients(kind):
    m = Head(kind, dim=8, hidden=12, classes=6)
    x = torch.randn(7, 8)
    pred, v, t, z = m(x, x)
    assert pred.shape == (7, 6)
    if kind.startswith("gmu"):
        assert v.shape == t.shape == pred.shape
        if kind != "gmu_no_gate":
            assert z.shape == (7, 12) and bool(((z >= 0) & (z <= 1)).all())
    pred.sum().backward()
    assert any(p.grad is not None for p in m.parameters())
    for missing in ("image", "text"):
        assert torch.isfinite(m.eval()(x, x, missing=missing)[0]).all()


def test_modality_dropout_exclusive_and_learnable():
    torch.manual_seed(42)
    a, b = modality_masks(10000, 0.15, torch.device("cpu"))
    assert not (a & b).any()
    assert 0.13 < a.float().mean() < 0.17 and 0.13 < b.float().mean() < 0.17
    m = Head("gmu", dim=8, classes=6)
    x = torch.randn(3, 8)
    m.eval()(x, x, missing="text")[0].sum().backward()
    assert m.missing_t.grad.abs().sum() > 0


def test_paired_inference_statistics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 0, 1])
    pair = paired_stats(y, p, p, 2, 10)
    assert pair["mcnemar_exact_p"] == 1 and pair["delta_ci_low"] == pair["delta_ci_high"] == 0
    out = score(y, np.column_stack([p, 1 - p]), 2)
    assert out["macro_f1"] == out["top1"] == 0.5 and out["top5"] == 1


def test_atomic_pytorch_checkpoint_roundtrip(tmp_path):
    from a3.common import publish

    path = tmp_path / "run" / "best.pt"
    weights = Head("img_mlp", dim=8, hidden=4, classes=3).state_dict()
    publish(path, lambda tmp: torch.save(weights, tmp))
    restored = torch.load(path, map_location="cpu", weights_only=True)
    assert all(torch.equal(restored[k], v) for k, v in weights.items())
