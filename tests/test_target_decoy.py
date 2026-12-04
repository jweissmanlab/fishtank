import json

import numpy as np
import pandas as pd
import pytest

from fishtank.decode import target_decoy as td
from fishtank.scripts.calibrate_psf_script import calibrate_psf
from fishtank.scripts.score_spots_script import score_spots


def test_qvalues_simple():
    # scores: 4 targets above 1 decoy above 1 target; 1 target and 1 decoy codeword
    scores = np.array([6, 5, 4, 3, 2, 1.0])
    is_decoy = np.array([0, 0, 0, 0, 1, 0], bool)
    q = td.qvalues(scores, is_decoy, n_targets=1, n_decoys=1)
    np.testing.assert_allclose(q[:4], 0)
    assert q[4] == pytest.approx(0.2) and q[5] == pytest.approx(0.2)
    assert np.isnan(td.qvalues(np.array([np.nan]), np.array([False]), 1, 1)[0])


def test_qvalues_ties_share_threshold():
    q = td.qvalues(np.array([2.0, 1.0, 1.0]), np.array([False, True, False]), 1, 1)
    assert q[1] == q[2] == pytest.approx(0.5)


def _synthetic(n_fov=6, seed=0, n_t=10, n_d=10):
    """Real molecules (target only) + junk spread evenly over target and decoy codewords."""
    rng = np.random.default_rng(seed)
    rows = []
    for fov in range(n_fov):
        n_real, n_junk = 2000, 400
        real = pd.DataFrame(
            {
                "intBC_dist": rng.beta(2, 8, n_real) * 0.7,
                "intBC_intensity": rng.lognormal(0, 0.4, n_real),
                "intBC_snr": rng.lognormal(1.5, 0.3, n_real),
                "true": True,
            }
        )
        junk = pd.DataFrame(
            {
                "intBC_dist": rng.uniform(0.3, 0.7, n_junk),
                "intBC_intensity": rng.lognormal(-1, 0.5, n_junk),
                "intBC_snr": rng.lognormal(0.5, 0.3, n_junk),
                "true": False,
            }
        )
        d = pd.concat([real, junk], ignore_index=True)
        code = np.where(d["true"], rng.integers(0, n_t, len(d)), rng.integers(0, n_t + n_d, len(d)))
        d["intBC"] = [f"cw{c}" for c in code]
        d["decoy"] = code >= n_t
        d["fov"] = fov
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("model", ["boosting", "logistic"])
def test_score_and_q_calibrated(model):
    d = _synthetic()
    X, used = td.feature_matrix(d, td.DEFAULT_FEATURES)
    assert used == ["intBC_dist", "log_intBC_intensity", "log_intBC_snr"]
    s = td.score(X, d.decoy.values, d.fov.values, model=model, features=used)
    q = td.qvalues(s, d.decoy.values, 10, 10)
    keep = (q <= 0.05) & ~d.decoy.values
    true_fdr = (~d["true"].values[keep]).mean()
    assert keep.sum() > 0.8 * d["true"].sum()
    assert true_fdr < 0.08


def test_score_spots_end_to_end(tmp_path):
    d = _synthetic(n_fov=4)
    d["HEK3"] = np.where(np.arange(len(d)) % 2, "None", "AGT")
    for fov, g in d.drop(columns="true").groupby("fov"):
        g.to_csv(tmp_path / f"spots_{fov}.csv", index=False)
    cw = pd.DataFrame({"r1": 1, "decoy": [False] * 10 + [True] * 10}, index=[f"cw{i}" for i in range(20)])
    cw.to_csv(tmp_path / "codewords.csv")
    out = tmp_path / "scored.csv"
    score_spots(tmp_path, out, model="logistic")
    s = pd.read_csv(out)
    assert {"intBC_score", "intBC_q"} <= set(s.columns) and len(s) == len(d)
    assert set(pd.read_csv(out, keep_default_na=False).HEK3) == {"None", "AGT"}
    qc = pd.read_csv(tmp_path / "scored_fovs.csv")
    assert list(qc.fov) == [0, 1, 2, 3] and (qc.flag.isna() | (qc.flag == "")).all()
    score_spots(tmp_path, out, model="logistic", filter=True, query="intBC_intensity > 0.5")
    s = pd.read_csv(out)
    assert (s.intBC_q <= 0.01).all() and not s.decoy.any() and (s.intBC_intensity > 0.5).all()


def _write_pass1(tmp_path, edge_only=False):
    """Three synthetic pass-1 FOVs (256 x 256); ``edge_only`` puts every molecule outside the central quarter."""
    rng = np.random.default_rng(0)
    bits = ["r1", "r2", "r3", "r4"]
    cb = pd.DataFrame([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]], columns=bits)
    cb.index = ["a", "b", "c", "d"]
    cb["decoy"] = [False, False, False, True]
    cb.to_csv(tmp_path / "codewords.csv")
    for fov in range(3):
        n = 3000
        k = rng.integers(0, 3, n)
        hi = 60 if edge_only else 256
        s = pd.DataFrame({"fov": fov, "x": rng.uniform(0, hi, n), "y": rng.uniform(0, hi, n)})
        s["intBC"] = cb.index[k]
        s["intBC_dist"] = rng.uniform(0, 0.4, n)
        s["intBC_intensity"] = rng.lognormal(-0.3, 0.3, n)
        s["decoy"] = False
        on = np.array([100.0, 200.0, 300.0, 400.0]) * (1 + 0.1 * fov)
        for b, bit in enumerate(bits):
            s[bit] = cb[bit].values[k] * on[b] * s.intBC_intensity
        s.to_csv(tmp_path / f"spots_{fov}.csv", index=False)
        ch = pd.DataFrame({"bit": bits, "color": [637, 637, 545, 545], "on_level": on, "off_level": 0.1 * on})
        ch.to_csv(tmp_path / f"channels_{fov}.csv", index=False)
        info = {
            "fov": fov,
            "image_shape": [5, 256, 256],
            "level_source": "bootstrap",
            "kernel_measured": [1.4 + 0.1 * fov, 2.3, 2.3],
            "illumination": None,
        }
        with open(tmp_path / f"info_{fov}.json", "w") as f:
            json.dump(info, f)


def test_calibrate_psf_pools_levels(tmp_path):
    _write_pass1(tmp_path)
    out = tmp_path / "calib"
    calibrate_psf(tmp_path, out)
    c = json.load(open(out / "calibration.json"))
    assert c["kernel_sigma"] == [1.5, 2.3, 2.3]
    assert c["bits"]["r1"]["on"] == pytest.approx(110) and c["bits"]["r4"]["on"] == pytest.approx(440)
    assert c["bits"]["r2"]["off"] == pytest.approx(0.1)
    g = np.load(out / "illumination_637.npy")
    assert g.shape == (256, 256) and g.min() > 0.8  # no vignetting simulated


def test_calibrate_psf_amp_median_without_central_molecules(tmp_path):
    _write_pass1(tmp_path, edge_only=True)
    calibrate_psf(tmp_path, tmp_path / "calib", illumination=False)
    c = json.load(open(tmp_path / "calib" / "calibration.json"))
    assert np.isfinite(c["amp_median"]) and c["amp_median"] > 0
