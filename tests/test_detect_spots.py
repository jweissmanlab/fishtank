import logging
import os

import numpy as np
import pytest
import skimage as ski

import fishtank as ft


def test_detect_spots_3d(caplog):
    parser = ft.scripts.detect_spots_script.get_parser()
    args = parser.parse_args(
        [
            "-i",
            "./tests/data/merfish",
            "-o",
            "./tests/output/spots",
            "--fov",
            "0",
            "--ref_series",
            "H0R1",
            "--common_bits",
            "r52,r53",
            "--filter",
            "unsharp_mask",
            "--filter_args",
            "sigma=10",
            "--z_drift",
            "True",
        ]
    )
    with caplog.at_level(logging.INFO):
        kwargs = vars(args)
        kwargs.pop("func")
        ft.scripts.detect_spots(**kwargs)
    assert "Detecting spots with threshold 1000" in caplog.text
    assert "Detected 100 spots" in caplog.text
    assert "Series drift: [0 0 0]" in caplog.text
    assert "Saving results in tests/output/spots" in caplog.text
    # Drift QC plots are opt-in (fishtank plot-drift); detect-spots does not make them
    assert not os.path.exists("tests/output/spots/drift_qc.png")


def test_detect_spots_scale_factor_mismatch_warns(caplog):
    parser = ft.scripts.detect_spots_script.get_parser()
    args = parser.parse_args(
        [
            "-i",
            "./tests/data/merfish",
            "-o",
            "./tests/output/spots",
            "--fov",
            "0",
            "--ref_series",
            "H0R1",
            "--common_bits",
            "r52,r53",
            "--filter",
            "unsharp_mask",
            "--filter_args",
            "sigma=10",
            "--z_drift",
            "True",
            "--scale_factor",
            "0.09",  # XML objective resolution is 0.107
        ]
    )
    with caplog.at_level(logging.WARNING):
        kwargs = vars(args)
        kwargs.pop("func")
        ft.scripts.detect_spots(**kwargs)
    assert "does not match the objective resolution" in caplog.text


def test_detect_spots_common_norm_multi_series(caplog):
    """Detect spots from barcode bits spread across series with per-bit normalization and z window."""
    parser = ft.scripts.detect_spots_script.get_parser()
    args = parser.parse_args(
        [
            "-i",
            "./tests/data/merfish",
            "-o",
            "./tests/output/spots_norm",
            "--fov",
            "0",
            "--ref_series",
            "H0R1",
            "--common_bits",
            "r52,r53,r1,r2,r3,r4,r5,r6",
            "--filter",
            "unsharp_mask",
            "--filter_args",
            "sigma=10",
            "--common_norm",
            "True",
            "--spot_z_radius",
            "1",
        ]
    )
    with caplog.at_level(logging.INFO):
        kwargs = vars(args)
        kwargs.pop("func")
        ft.scripts.detect_spots(**kwargs)
    assert "Getting normalized common bit max projection" in caplog.text
    assert "Bit r52 normalization scale" in caplog.text
    assert "Bit r6 normalization scale" in caplog.text
    assert "Saving results in tests/output/spots_norm" in caplog.text


def test_detect_spots_common_norm_excluded_common_bit(caplog):
    """A common bit of the reference series that is also excluded is left out, not mislabelled."""
    parser = ft.scripts.detect_spots_script.get_parser()
    args = parser.parse_args(
        [
            "-i",
            "./tests/data/merfish",
            "-o",
            "./tests/output/spots_norm_excluded",
            "--fov",
            "0",
            "--ref_series",
            "H0R1",
            "--common_bits",
            "r52,r53,r1",
            "--exclude_bits",
            "DAPI,empty,r53",
            "--common_norm",
            "True",
        ]
    )
    with caplog.at_level(logging.INFO):
        kwargs = vars(args)
        kwargs.pop("func")
        ft.scripts.detect_spots(**kwargs)
    assert "Bit r52 normalization scale" in caplog.text
    assert "Bit r1 normalization scale" in caplog.text
    assert "Bit r53 normalization scale" not in caplog.text


def test_get_filter_skimage_by_name():
    img = np.random.default_rng(0).random((32, 32))
    f = ft.scripts.detect_spots_script._get_filter("gaussian", {"sigma": 2})
    assert np.allclose(f(img), ski.filters.gaussian(img, sigma=2))


if __name__ == "__main__":
    pytest.main(["-v", __file__])


def test_load_reg_img_z_slice_list(monkeypatch):
    # A list of reg_z_slice gives the max over those slices; a single int is unchanged.
    monkeypatch.setattr(ft.scripts.detect_spots_script, "_remove_hot_pixels", lambda img: img)
    load = ft.scripts.detect_spots_script._load_reg_img
    channels = ft.io.read_color_usage("./tests/data/merfish/color_usage.csv")
    args = ("./tests/data/merfish", 0, "H0R1", "beads", None, channels, "{series}/Conv_zscan_{fov}.dax")
    z0, z2 = load(*args, reg_z_slice=0), load(*args, reg_z_slice=2)
    assert z0.ndim == 2
    assert np.array_equal(load(*args, reg_z_slice=[0, 2]), np.maximum(z0, z2))


def test_reg_z_slice_parses_one_or_more_ints():
    parser = ft.scripts.detect_spots_script.get_parser()
    base = ["-i", "in", "--fov", "0", "--ref_series", "H0R1", "--common_bits", "r52"]
    assert parser.parse_args(base).reg_z_slice is None
    assert parser.parse_args(base + ["--reg_z_slice", "1"]).reg_z_slice == [1]
    assert parser.parse_args(base + ["--reg_z_slice", "0", "1", "2"]).reg_z_slice == [0, 1, 2]


def test_detect_spots_reg_z_slice_list(caplog):
    parser = ft.scripts.detect_spots_script.get_parser()
    args = parser.parse_args(
        ["-i", "./tests/data/merfish", "-o", "./tests/output/spots_reg_z", "--fov", "0", "--ref_series", "H0R1",
         "--common_bits", "r52,r53", "--reg_z_slice", "0", "2"]
    )
    with caplog.at_level(logging.INFO):
        kwargs = vars(args)
        kwargs.pop("func")
        ft.scripts.detect_spots(**kwargs)
    assert "Series drift: [0 0]" in caplog.text
