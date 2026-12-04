import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fishtank.scripts.decode_psf_script import DEFAULT_KERNEL, _load_strategy, _resolve_kernel, _tile_jobs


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
