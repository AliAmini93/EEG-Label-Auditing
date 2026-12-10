"""Window recipe (OAS vs scikit-learn) and the grouped networks on tiny synthetic tensors (CPU)."""

import numpy as np
import pytest

from eeg_label_auditing import windowing


def test_oas_matches_sklearn_up_to_floor():
    from sklearn.covariance import oas as sk_oas

    x = np.random.default_rng(0).standard_normal((512, 6))
    mine = windowing.oas(x)
    sk = sk_oas(x, assume_centered=False)[0]
    floor = max(1e-10 * np.trace(sk) / 6, 1e-12)
    assert np.allclose(mine - floor * np.eye(6), sk, rtol=1e-10, atol=1e-12)


def test_window_filter_is_causal_from_own_first_sample():
    seg = np.random.default_rng(1).standard_normal((3, 1024))
    a = windowing.bandpass_window(seg, 8, 30, 512)
    b = windowing.bandpass_window(seg[:, :512], 8, 30, 512)
    assert np.allclose(a[:, :512], b)                       # later samples never affect earlier output
    assert windowing.eeg_window(seg).shape == (3, 256)


@pytest.mark.parametrize("name", ["EEGNet", "Shallow"])
def test_grouped_network_runs_and_is_deterministic(name):
    torch = pytest.importorskip("torch")
    from eeg_label_auditing import networks

    rng = np.random.default_rng(2)
    n = 40
    X = torch.as_tensor(rng.standard_normal((n, 4, 256)).astype(np.float32))
    fold = np.arange(n) % 5
    labels = np.stack([np.tile([0, 1], n // 2), np.tile([1, 0], n // 2)]).astype(np.int64)
    kw = dict(seed=11, device=torch.device("cpu"), epochs=2, max_group=10)
    r1 = networks.run_pipeline_readouts(name, X, fold, labels, score_epochs=(1, 2), **kw)
    r2 = networks.run_pipeline_readouts(name, X, fold, labels, score_epochs=(1, 2), **kw)
    assert r1["pred_ep"].shape == (2, 2, n) and r1["score"].shape == (2, 2, n)
    assert np.array_equal(r1["pred_ep"], r2["pred_ep"])
    pred, score = networks.run_pipeline(name, X, fold, labels, **kw)
    assert pred.shape == (2, n) and np.isfinite(score).all()
