import numpy as np
import pytest

from fishtank.decode import psf_mixture as pm


def _codebook():
    # 4 codewords of weight 3 over 8 bits, pairwise distance >= 4
    return np.array(
        [
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0],
            [1, 0, 0, 1, 0, 0, 1, 0],
            [0, 1, 0, 0, 1, 0, 0, 1],
        ],
        dtype=float,
    )


def _render(molecules, shape=(9, 64, 64), sigma=(1.0, 2.0, 2.0), n_bits=8, codebook=None):
    """Sum of Gaussian molecules: list of (z, y, x, codeword index, amplitude) -> (B, Z, Y, X) image."""
    codebook = _codebook() if codebook is None else codebook
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    img = np.zeros((n_bits, *shape), np.float32)
    for z, y, x, k, a in molecules:
        g = np.exp(-0.5 * (((zz - z) / sigma[0]) ** 2 + ((yy - y) / sigma[1]) ** 2 + ((xx - x) / sigma[2]) ** 2))
        img += a * codebook[k][:, None, None, None] * g[None]
    return img


def test_sample_matched_equals_filter():
    rng = np.random.default_rng(0)
    img = rng.random((7, 32, 32)).astype(np.float32)
    full = pm.matched_filter(img, (0.7, 1.5, 1.5))
    z, y, x = np.array([3, 0, 6]), np.array([10, 0, 31]), np.array([20, 5, 31])
    np.testing.assert_allclose(pm.sample_matched(img, z, y, x, (0.7, 1.5, 1.5)), full[z, y, x], rtol=1e-4)


def test_greedy_resolves_overlapping_molecules():
    # two different codewords 3 px apart (closer than the spot width) plus one isolated molecule
    img = _render([(4, 30, 30, 0, 1.0), (4, 30, 33, 1, 0.6), (4, 12, 50, 2, 0.8)])
    R = pm.matched_filter(img, (0.7, 1.5, 1.5))
    R /= R.max()
    sigma_k = tuple(np.sqrt(np.array([1.0, 2.0, 2.0]) ** 2 + np.array([0.7, 1.5, 1.5]) ** 2))
    mol = pm.greedy_decode(R, _codebook(), kernel_sigma=sigma_k, cand_threshold=0.3, max_dist=0.5, min_amplitude=0.1)
    found = {(int(r.k), int(r.y), int(r.x)) for r in mol.itertuples()}
    assert {k for k, _, _ in found} == {0, 1, 2}
    assert len(mol) == 3
    near = {k: (y, x) for k, y, x in found}
    assert abs(near[0][1] - 30) <= 1 and abs(near[1][1] - 33) <= 1


def test_unmix_separates_amplitudes():
    sigma_k = (1.0, 2.0, 2.0)
    pos = np.array([[4.0, 30.0, 30.0], [4.0, 30.0, 33.0], [4.0, 5.0, 5.0]])
    true = np.array([[1.0, 0.0], [0.0, 2.0], [0.5, 0.5]])
    d = (pos[:, None, :] - pos[None, :, :]) / np.array(sigma_k)
    G = np.exp(-0.5 * (d**2).sum(-1))
    values = G @ true  # what the matched filter reads at each molecule
    u, overlap = pm.unmix(values, pos, sigma_k)
    np.testing.assert_allclose(u, true, atol=1e-6)
    assert overlap[0] > 0 and overlap[2] == 0


def test_nearest_codeword():
    cb = _codebook()
    amps = np.array([[2, 2, 2, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0.2]], dtype=float)
    k, dist, amp, mag, off = pm.nearest_codeword(amps, cb)
    assert k.tolist() == [0, 1]
    assert dist[0] == pytest.approx(0, abs=1e-6)
    assert amp.tolist() == pytest.approx([2, 1])
    assert off[1] == pytest.approx(0.2)


def test_greedy_rejects_unequal_weights():
    with pytest.raises(ValueError):
        pm.greedy_decode(np.zeros((3, 3, 8, 8), np.float32), np.array([[1, 0, 0], [1, 1, 0]]))


def test_pixel_decode_finds_separated_molecules():
    img = _render([(4, 20, 20, 0, 1.0), (4, 44, 44, 3, 0.8)])
    R = pm.matched_filter(img, (0.7, 1.5, 1.5))
    R /= R.max()
    mol = pm.pixel_decode(R, _codebook(), min_magnitude=0.3, max_dist=0.5)
    assert sorted(mol.k.tolist()) == [0, 3]
    assert set(map(tuple, mol[["y", "x"]].values.tolist())) == {(20, 20), (44, 44)}
    assert (mol.n_pix > 10).all()


def test_off_levels_restore_distance():
    """A constant leak into OFF bits inflates the distance unless the OFF level is modelled."""
    rng = np.random.default_rng(1)
    codebook = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1]], float)
    off = np.array([0.0, 0.3, 0.0, 0.3, 0.0, 0.3])
    amps = codebook[[0, 1, 2, 0]] + (1 - codebook[[0, 1, 2, 0]]) * off
    amps = amps * rng.uniform(1, 3, (4, 1))
    k0, d0, *_ = pm.nearest_codeword(amps, codebook)
    k1, d1, a1, _, excess = pm.nearest_codeword(amps, codebook, off)
    assert list(k1) == [0, 1, 2, 0]
    assert np.all(d1 < 1e-4) and np.all(d0 > 0.1)
    assert np.allclose(excess, 0, atol=1e-6)


def test_greedy_subtracts_off_levels():
    """With OFF levels modelled, peel-off removes the leak so it is not fitted as another molecule."""
    codebook = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]], float)
    off = np.array([0.0, 0.0, 0.4, 0.4])
    K = pm.response_kernel((1.0, 2.0, 2.0), (3, 6, 6))
    R = np.zeros((4, 9, 33, 33), np.float32)
    t = codebook[0] + (1 - codebook[0]) * off
    for b in range(4):
        R[b, 1:8, 10:23, 10:23] += 2 * t[b] * K
    mol = pm.greedy_decode(R, codebook, kernel_sigma=(1.0, 2.0, 2.0), off=off, cand_threshold=0.2)
    assert len(mol) == 1 and mol.k[0] == 0
    assert mol.dist0[0] < 0.05
    assert np.abs(R).max() < 0.05


def test_merge_duplicates_keeps_brightest():
    import pandas as pd

    mol = pd.DataFrame(
        {
            "z": [4, 6, 4, 4, 10],
            "y": [30, 30, 30, 50, 30],
            "x": [30, 31, 30, 50, 30],
            "k": [0, 0, 1, 0, 0],
            "amp0": [0.5, 1.0, 0.7, 0.4, 0.9],
        }
    )
    out = pm.merge_duplicates(mol, (2, 1, 1))
    # molecules 0 and 1 (same codeword, 2 slices and 1 px apart) merge into 1; the different codeword, the far
    # molecule and the one 6 slices away stay
    assert len(out) == 4
    assert set(map(tuple, out[["z", "k"]].values)) == {(6, 0), (4, 1), (4, 0), (10, 0)}
    assert out.loc[(out.z == 6), "merged"].item() == 1
    assert len(pm.merge_duplicates(mol, (0, 1, 1))) == 5


def test_decoy_weights_downweight_bins_with_decoys():
    rng = np.random.default_rng(0)
    # real molecules: small distance; junk: large distance, spread over 10 targets + 10 decoys
    dist = np.r_[rng.uniform(0, 0.25, 500), rng.uniform(0.45, 0.6, 400)]
    amp = rng.uniform(0.5, 1.5, 900)
    is_decoy = np.r_[np.zeros(500, bool), rng.random(400) < 0.5]
    w = pm.decoy_weights(dist, amp, is_decoy, n_targets=10, n_decoys=10)
    assert np.all(w[is_decoy] == 0)
    assert w[:500].mean() > 0.95
    assert w[500:][~is_decoy[500:]].mean() < 0.3
    assert np.all(pm.decoy_weights(dist, amp, np.zeros(900, bool), 10, 0) == 1)


def test_weighted_median():
    assert pm.weighted_median([1, 2, 3, 100], [1, 1, 1, 0]) == 2
    assert pm.weighted_median([1, 2, 3], [0, 0, 5]) == 3
    assert np.isnan(pm.weighted_median([1, 2], [0, 0]))


def test_measure_kernel_recovers_width():
    sigma = (1.0, 2.0, 2.0)
    mols = [(6, 20, 20, 0, 1.0), (6, 20, 60, 1, 1.0), (6, 60, 20, 2, 1.0), (6, 60, 60, 3, 1.0)]
    mols += [(6, 40, 40, 0, 0.8), (6, 20, 40, 1, 0.9), (6, 40, 20, 2, 1.2), (6, 60, 40, 3, 1.1)]
    mols += [(6, 40, 60, 0, 1.0), (6, 30, 30, 1, 1.0), (6, 50, 50, 2, 1.0)]
    img = _render(mols, shape=(13, 80, 80), sigma=sigma)
    import pandas as pd

    m = pd.DataFrame(mols, columns=["z", "y", "x", "k", "amp0"])
    fs = (0.7, 1.5, 1.5)
    got, n = pm.measure_kernel(img, m, _codebook(), fs, radius=(4, 6, 6))
    expect = np.sqrt(np.array(sigma) ** 2 + np.array(fs) ** 2)  # Gaussian convolved with the matched filter
    assert n == len(mols)
    np.testing.assert_allclose(got, expect, rtol=0.12)


def test_codeword_margin():
    cb = _codebook()
    a = np.array([cb[0], 0.5 * cb[0] + 0.5 * cb[1]])
    m = pm.codeword_margin(a, cb)
    assert m[0] > 0.5 and m[1] < 1e-6


def test_fit_illumination_recovers_vignetting():
    rng = np.random.default_rng(1)
    Y = X = 512
    y, x = rng.uniform(0, Y, 40000), rng.uniform(0, X, 40000)
    gain = 1 - 0.5 * (((y - Y / 2) / (Y / 2)) ** 2 + ((x - X / 2) / (X / 2)) ** 2) / 2
    v = gain * rng.lognormal(0, 0.2, len(y))
    g = pm.fit_illumination(y, x, v, (Y, X), grid=16)
    assert g.shape == (Y, X) and g.max() == pytest.approx(1)
    assert g[Y // 2, X // 2] > 0.95 and 0.4 < g[5, 5] < 0.65


def test_unmix_skips_huge_clusters():
    pos = np.array([[0.0, 0.0, float(i)] for i in range(30)] + [[0.0, 100.0, 100.0]])
    values = np.ones((31, 2))
    u, overlap = pm.unmix(values, pos, (1.0, 1.0, 1.0), max_cluster=10)
    assert np.isnan(overlap[:30]).all() and overlap[30] == 0
    np.testing.assert_allclose(u[:30], 1.0)
