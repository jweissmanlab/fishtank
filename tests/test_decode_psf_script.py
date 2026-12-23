import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from fishtank.scripts.decode_psf_script import DEFAULT_KERNEL, _load_strategy, _resolve_kernel, _tile_jobs, decode_psf


def test_numba_is_a_dependency():
    # psf_mixture imports numba, and fishtank.decode imports psf_mixture on every `import fishtank`
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    deps = re.search(r"^dependencies = \[(.*?)^\]", text, re.S | re.M).group(1)
    assert re.search(r'^\s*"numba[<>=!~"]', deps, re.M)


def _strategy(tmp_path, whitelist=""):
    cb = pd.DataFrame(np.eye(4, dtype=int), index=list("abcd"), columns=["r1", "r2", "r3", "r4"])
    cb.to_csv(tmp_path / "codebook.csv")
    pd.DataFrame(
        {"name": ["intBC"], "method": ["psf_mixture"], "file": [tmp_path / "codebook.csv"], "whitelist": [whitelist]}
    ).to_csv(tmp_path / "strategy.csv", index=False)
    return tmp_path / "strategy.csv"


def test_load_strategy_caps_decoys(tmp_path, caplog):
    # no whitelist: every codeword is a target, none is left for decoys
    name, cb, _ = _load_strategy(_strategy(tmp_path), decoys=64)
    assert name == "intBC" and len(cb) == 4 and cb.attrs["decoys"] == set()
    assert "Only 0 off-whitelist codewords" in caplog.text
    # whitelist of two: the other two become decoys
    pd.Series(["a", "b"]).to_csv(tmp_path / "whitelist.tsv", sep="\t", header=False, index=False)
    _, cb, _ = _load_strategy(_strategy(tmp_path, tmp_path / "whitelist.tsv"), decoys=64)
    assert cb.attrs["decoys"] == {"c", "d"} and list(cb.index[:2]) == ["a", "b"]


def test_resolve_kernel():
    assert _resolve_kernel(None, None) == DEFAULT_KERNEL
    assert _resolve_kernel(None, {"bits": {}}) == DEFAULT_KERNEL  # calibration without a kernel
    assert _resolve_kernel(None, {"kernel_sigma": [1.3, 2.4, 2.4]}) == (1.3, 2.4, 2.4)
    assert _resolve_kernel(None, {"kernel_sigma": [np.nan, 2.4, 2.4]}) == DEFAULT_KERNEL
    assert _resolve_kernel((1, 2, 2), {"kernel_sigma": [1.3, 2.4, 2.4]}) == (1.0, 2.0, 2.0)


@pytest.mark.parametrize("shape", [(2304, 2048), (2048, 2304), (512, 512)])
def test_tile_jobs_cover_non_square_images(shape):
    tile = 256
    jobs = _tile_jobs(shape, tile)
    covered = np.zeros(shape, bool)
    for y, x in jobs:
        covered[y : y + tile, x : x + tile] = True
    assert covered.all() and len(jobs) == len(set(jobs))
    # the first tiles are around the image centre
    y, x = jobs[0]
    assert abs(y + tile / 2 - shape[0] / 2) <= tile / 2 and abs(x + tile / 2 - shape[1] / 2) <= tile / 2


BITS = {"H1": ("r1", "r2"), "H2": ("r3", "r4"), "H3": ("r5", "r6")}
DRIFT = {"H1": (0, 0), "H2": (2, -3), "H3": (-4, 1)}  # (y, x) shift that brings each series back to H1
N_Z, SIZE = 12, 128


def _render(points, z_planes, sigma, amplitude):
    zz, yy, xx = np.meshgrid(z_planes, np.arange(SIZE), np.arange(SIZE), indexing="ij")
    img = np.zeros(zz.shape)
    for z, y, x in points:
        d = ((zz - z) / sigma[0]) ** 2 + ((yy - y) / sigma[1]) ** 2 + ((xx - x) / sigma[2]) ** 2
        img += amplitude * np.exp(-d / 2)
    return img


def _write_fov(path, bead_z):
    """Three series with beads at ``bead_z`` and two data colors at z = 0.5, 1.0, ...; returns the molecules."""
    rng = np.random.default_rng(0)
    grid = np.arange(14, SIZE - 13, 12)
    mol = pd.DataFrame([(y, x) for y in grid for x in grid], columns=["y", "x"])
    mol["z"] = rng.integers(2, N_Z - 2, len(mol))
    codes = [np.isin(range(6), pair).astype(int) for pair in itertools.combinations(range(6), 2)]
    codebook = pd.DataFrame(codes, index=[f"c{i}" for i in range(15)], columns=[f"r{i}" for i in range(1, 7)])
    mol["code"] = rng.choice(codebook.index, len(mol))
    codebook.to_csv(path / "codebook.csv")
    pd.DataFrame(
        {"name": ["intBC"], "method": ["psf_mixture"], "file": [path / "codebook.csv"], "whitelist": [""]}
    ).to_csv(path / "strategy.csv", index=False)

    data_z = 0.5 * np.arange(1, N_Z + 1)
    table = [(488, z) for z in bead_z] + [(c, z) for z in data_z for c in (560, 650)]
    pd.DataFrame(table, columns=["color", "z"]).to_csv(path / "frames.csv")
    pd.DataFrame(
        [(s, path / "frames.csv", *bits, "beads") for s, bits in BITS.items()],
        columns=["series", "frames", "560", "650", "488"],
    ).to_csv(path / "color_usage.csv", index=False)

    beads = np.column_stack([np.zeros(12), rng.uniform(15, SIZE - 15, (12, 2))])
    bead_img = _render(beads, bead_z, (1, 1.5, 1.5), 5000)
    for s, bits in BITS.items():
        stacks = {488: bead_img}
        for color, bit in zip((560, 650), bits, strict=True):
            on = mol[mol.code.map(codebook[bit]) == 1]
            stacks[color] = _render(on[["z", "y", "x"]].values, np.arange(N_Z), (1.33, 2.24, 2.24), 3000)
        frames = np.concatenate([bead_img, np.stack([stacks[560], stacks[650]], axis=1).reshape(-1, SIZE, SIZE)])
        frames = np.roll(frames, (-DRIFT[s][0], -DRIFT[s][1]), axis=(1, 2)) + rng.normal(200, 5, frames.shape)
        (path / s).mkdir()
        frames.astype(np.uint16).tofile(path / s / "Conv_zscan_0.dax")
        (path / s / "Conv_zscan_0.xml").write_text(
            "<settings><mosaic><objective>obj</objective><obj>60x,0.1</obj><flip_horizontal>False</flip_horizontal>"
            "<flip_vertical>False</flip_vertical><transpose>False</transpose></mosaic>"
            f"<camera1><x_pixels>{SIZE}</x_pixels><y_pixels>{SIZE}</y_pixels></camera1>"
            f"<acquisition><stage_position>0,0</stage_position><number_frames>{len(frames)}</number_frames></acquisition>"
            "<focuslock><hardware_z_scan><z_offsets>0</z_offsets></hardware_z_scan></focuslock></settings>"
        )
    return mol


@pytest.mark.parametrize(
    "bead_z",
    [[-0.5, 0.0, 0.5], 0.5 * np.arange(1, N_Z + 1)],
    ids=["beads_at_3_z", "beads_at_every_z"],
)
def test_decode_psf_uses_every_data_plane(tmp_path, bead_z):
    mol = _write_fov(tmp_path, bead_z)
    decode_psf(
        tmp_path, 0, tmp_path / "strategy.csv", "H1", output=tmp_path / "out", decoys=0, max_z_drift=2, tile=64, threads=1
    )
    info = json.loads((tmp_path / "out" / "info_0.json").read_text())
    assert info["image_shape"] == [N_Z, SIZE, SIZE]
    channels = pd.read_csv(tmp_path / "out" / "channels_0.csv").drop_duplicates("series").set_index("series")
    for s, (dy, dx) in DRIFT.items():
        assert channels.loc[s, ["z_drift", "y_drift", "x_drift"]].tolist() == [0, dy, dx]
    # every molecule is found once, at its own plane, with its own codeword
    spots = pd.read_csv(tmp_path / "out" / "spots_0.csv")
    assert len(spots) == len(mol)
    dist, i = cKDTree(spots[["z", "y", "x"]].values).query(mol[["z", "y", "x"]].values)
    assert dist.max() <= 1
    assert (spots.intBC.values[i] == mol.code.values).all()
    # z indexes the data planes, which start at 0.5 um
    np.testing.assert_allclose(spots.global_z, 0.5 * (spots.z + 1))
