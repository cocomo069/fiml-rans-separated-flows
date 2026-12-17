"""Thread control of fiml.train: variant A must be able to
train on one thread while other solvers run. Tiny synthetic data,
seconds of CPU."""
from __future__ import annotations

import numpy as np
import pytest

from fiml import train


def test_default_is_two_threads():
    assert train.N_THREADS == 2 or "FIML_TRAIN_THREADS" in __import__("os").environ


def test_cli_parses_threads():
    p = train.build_parser()
    a = p.parse_args(["--variant", "A", "--threads", "1"])
    assert a.variant == "A" and a.threads == 1
    assert p.parse_args([]).threads is None


def test_one_thread_is_applied(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(train, "N_THREADS", 1)
    monkeypatch.setattr(train, "LIMIT_GBT", True)
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (64, 7))
    y = X[:, 0] * 0.3
    w = np.ones(64)
    train.train_mlp(X, y, w, seed=0, epochs=1, batch_size=32)
    assert torch.get_num_threads() == 1
    rf = train.train_rf(X, y, w)
    assert rf.n_jobs == 1
    from threadpoolctl import threadpool_info  # noqa: F401  (import check)
    gbt = train.train_gbt(X, y, w)
    assert np.all(np.isfinite(gbt.predict(X)))
    monkeypatch.setattr(train, "N_THREADS", 2)
    train.train_mlp(X, y, w, seed=0, epochs=1, batch_size=32)
    assert torch.get_num_threads() == 2
