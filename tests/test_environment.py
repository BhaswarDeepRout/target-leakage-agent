"""Check that the environment matches requirements.txt and can do real work."""

import re
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
PINS = re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)$", REQUIREMENTS.read_text("utf-8"), re.M)


def test_python_version_and_utf8_mode():
    assert sys.version_info[:2] == (3, 12)
    assert sys.flags.utf8_mode == 1, "set PYTHONUTF8=1"


def test_every_requirement_is_pinned():
    lines = REQUIREMENTS.read_text("utf-8").splitlines()
    packages = [x for x in lines if x.strip() and not x.startswith(("#", "--"))]
    assert packages and len(packages) == len(PINS)


@pytest.mark.parametrize("name, pinned", PINS)
def test_installed_version_matches_pin(name, pinned):
    assert version(name) == pinned


def test_torch_is_the_cpu_build():
    import torch

    assert torch.__version__.endswith("+cpu")
    assert not torch.cuda.is_available()
    x = torch.ones(3, requires_grad=True)
    (x**2).sum().backward()
    assert x.grad.tolist() == [2.0, 2.0, 2.0]


def test_lightgbm_learns_a_simple_pattern():
    import pandas as pd
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    x = pd.DataFrame({"signal": rng.normal(size=600), "noise": rng.normal(size=600)})
    y = (x["signal"] > 0).astype(int)
    model = LGBMClassifier(n_estimators=20, random_state=0, verbose=-1)
    model.fit(x[:400], y[:400])
    assert roc_auc_score(y[400:], model.predict_proba(x[400:])[:, 1]) > 0.95


def test_matplotlib_can_save_a_plot(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1])
    fig.savefig(tmp_path / "plot.png")
    plt.close(fig)
    assert (tmp_path / "plot.png").stat().st_size > 0
