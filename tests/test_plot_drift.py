import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import fishtank as ft


@pytest.fixture
def drift():
    rng = np.random.default_rng(0)
    rows = [
        {"fov": fov, "series": series, "x_drift": rng.integers(-20, 20), "y_drift": rng.integers(-20, 20)}
        for fov in range(4)
        for series in ["H0R1", "H1R2", "H2R3"]
    ]
    return pd.DataFrame(rows)


def test_plot_drift(drift, tmp_path):
    rc_before = dict(mpl.rcParams)
    fig = ft.pl.plot_drift(drift, out=tmp_path / "drift.png", fontsize=14, scatter_max="auto", dmax="auto")
    assert (tmp_path / "drift.png").exists()
    assert len(fig.axes) == 5  # three panels plus two colorbars
    assert fig.axes[0].get_title().startswith("(1) drift vectors")
    # Font settings apply to the figure only, not to matplotlib's global state
    assert dict(mpl.rcParams) == rc_before
    plt.close(fig)


def test_plot_drift_script(drift, tmp_path):
    # channels_{fov}.csv has one row per channel, so each (fov, series) drift appears several times
    for fov, df in drift.groupby("fov"):
        df = pd.concat([df.assign(bit=f"r{i}") for i in range(3)])
        df.to_csv(tmp_path / f"channels_{fov}.csv", index=False)
    parser = ft.scripts.plot_drift_script.get_parser()
    kwargs = vars(parser.parse_args(["-i", str(tmp_path)]))
    kwargs.pop("func")
    n_figs = len(plt.get_fignums())
    ft.scripts.plot_drift(**kwargs)
    assert (tmp_path / "drift_qc.png").exists()
    assert len(plt.get_fignums()) == n_figs  # figure is closed after saving


def test_plot_drift_script_no_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        ft.scripts.plot_drift(input=tmp_path)
