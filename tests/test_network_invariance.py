"""Grouped networks: per-model labels stay inside their model (CPU, tiny synthetic inputs, 2 epochs).

Run single-threaded (torch.set_num_threads(1)). The tests compare two members of ONE grouped network (no one-at-a-time
fit; that comparison is in test_numerics.py). With ten CPU threads the members are not reduced in the same order, and
they differed by up to 2.5e-5 (EEGNet, flipped trial), 4.6e-5 (EEGNet, identical labels) and 6.7e-4 (ShallowConvNet)
after two epochs; with one thread the difference was 0. That is numerical non-determinism, not an own-label path
(PROVENANCE.md)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eeg_label_auditing import designs as ds  # noqa: E402
from eeg_label_auditing import networks  # noqa: E402

TOL = 1e-5


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    y = np.tile(np.repeat([0, 1], 5), 4)                       # 40 trials: 4 recording runs x 2 classes x 5
    rec = np.repeat(np.arange(4), 10)
    x = rng.standard_normal((40, 5, 4, 128)).astype(np.float32)
    x[y == 1, :, 0] *= 1.5
    return y, rec, x


def run(data, name, tag, labels_t):
    y, rec, x = data
    trial, off, fold = ds.folds(tag, y, rec, 3)
    X = torch.as_tensor(x[trial, off])
    pred, score = networks.run_pipeline(name, X, fold, labels_t[:, trial], seed=11, device="cpu", epochs=2, max_group=7)
    return pred, score, trial


@pytest.mark.parametrize("name", ["EEGNet", "Shallow"])
def test_own_label_cannot_reach_a_trial_grouped_network(data, name):
    y = data[0]
    lab = np.stack([y, y]).astype(np.int8)
    lab[1, 9] = 1 - lab[1, 9]
    pred, score, trial = run(data, name, "G500", lab)
    assert pred.shape == (2, 200)
    assert float(np.abs(score[0, trial == 9] - score[1, trial == 9]).max()) < TOL
    assert float(np.abs(score[0, trial != 9] - score[1, trial != 9]).max()) > 0.0   # the flip did enter other folds


def test_identical_label_runs_give_identical_models(data):
    y = data[0]
    lab = np.stack([y, y]).astype(np.int8)
    pred, score, _ = run(data, "EEGNet", "W500", lab)
    assert float(np.abs(score[0] - score[1]).max()) < TOL
