# Tests for .nd2 reading (added by Claude, 2026-12-15). The nd2 package cannot write files, so a fake
# nd2.ND2File serves known planes: plane (z, c) holds the value 10 * z + c + 1, plus a marker pixel at
# (y, x) = (0, 1) to check the microscope transform.
import json
import sys
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest

import fishtank as ft

N_Z, N_C, N_Y, N_X = 3, 2, 4, 5
MARKER = 1000


def _planes(order=("Z", "C", "Y", "X"), extra=None):
    data = np.zeros((N_Z, N_C, N_Y, N_X), dtype=np.uint16)
    for z in range(N_Z):
        for c in range(N_C):
            data[z, c] = 10 * z + c + 1
    data[:, :, 0, 1] = MARKER
    data = np.transpose(data, ["ZCYX".index(a) for a in order])
    sizes = {a: data.shape[i] for i, a in enumerate(order)}
    if extra:  # leading axes such as {"T": 1} or {"P": 2}
        for axis, n in reversed(list(extra.items())):
            data = np.stack([data] * n)
            sizes = {axis: n, **sizes}
    return data, sizes


class _FakeND2File:
    def __init__(self, data, sizes, names, indices=None, step=1.0, description=""):
        self._data, self.sizes, self._step = data, sizes, step
        self.text_info = {"description": description}
        indices = range(len(names)) if indices is None else indices
        self.metadata = SimpleNamespace(
            channels=[
                SimpleNamespace(channel=SimpleNamespace(name=n, index=i, excitationLambdaNm=None))
                for n, i in zip(names, indices, strict=True)
            ]
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def to_dask(self):
        return da.from_array(self._data, chunks=(1,) * (self._data.ndim - 2) + self._data.shape[-2:])

    def voxel_size(self):
        return SimpleNamespace(x=0.108, y=0.108, z=self._step)

    def _expand_coords(self):
        return {"Z": np.arange(self.sizes.get("Z", 1)) * self._step}

    def unstructured_metadata(self):
        pos = {"XPos": -1334.3, "YPos": -868.6, "ZPos": 3025.6, "ZPosAbsolute": True}
        return {"ImageMetadataSeqLV|0": {"SLxPictureMetadata": pos}}


@pytest.fixture
def fake_nd2(monkeypatch, tmp_path):
    """Install a fake nd2 module; returns a function that sets the file contents and returns the file path."""
    state = {}

    def set_file(order=("Z", "C", "Y", "X"), extra=None, names=("730", "640"), **kwargs):
        data, sizes = _planes(order, extra)
        state["file"] = _FakeND2File(data, sizes, list(names), **kwargs)
        return tmp_path / "Conv_Hyb0_0.nd2"

    monkeypatch.setitem(sys.modules, "nd2", SimpleNamespace(ND2File=lambda path: state["file"]))
    (tmp_path / "Conv_Hyb0_0.nd2").touch()
    yield set_file
    ft.io.set_microscope_params(None)


def test_read_nd2_metadata(fake_nd2):
    attrs = ft.io.read_nd2_metadata(fake_nd2(step=0.5))
    assert attrs["colors"] == [730, 640]
    assert attrs["z_offsets"] == [0.0, 0.5, 1.0]
    assert attrs["micron_per_pixel"] == pytest.approx(0.108)
    assert attrs["stage_position"] == [-1334.3, -868.6]
    assert attrs["number_frames"] == N_Z * N_C
    assert (attrs["x_pixels"], attrs["y_pixels"]) == (N_X, N_Y)
    assert not (attrs["transpose"] or attrs["flip_horizontal"] or attrs["flip_vertical"])


def test_read_nd2_channel_names(fake_nd2):
    assert ft.io.read_nd2_metadata(fake_nd2(names=("750nm", "DAPI_405")))["colors"] == [750, 405]


def test_read_nd2_magnification_skipped(fake_nd2):
    assert ft.io.read_nd2_metadata(fake_nd2(names=("60x 730", "100x_640nm")))["colors"] == [730, 640]


# NIS description text as written by the Nikon confocal (2026-12-11 PEtracer run), trimmed
_DYE_DESCRIPTION = """Metadata:
Dimensions: Z(41) x \u03bb(2)
Plane #1:
 Name: 60x CY5
 Camera Settings:   Exposure: 300 ms
  SpectraIII/Celesta/Ziva, MultiLaser(Celesta):
     Line:6; ExW:640; Power:100.0; On

Plane #2:
 Name: 60x DSRED
 Camera Settings:   Exposure: 500 ms
  SpectraIII/Celesta/Ziva, MultiLaser(Celesta):
     Line:3; ExW:488; Power:0.0; Off
     Line:5; ExW:545; Power:100.0; On
"""


def test_read_nd2_dye_names_use_laser_line(fake_nd2):
    path = fake_nd2(names=("60x CY5", "60x DSRED"), description=_DYE_DESCRIPTION)
    assert ft.io.read_nd2_metadata(path)["colors"] == [640, 545]
    img, attrs = ft.io.read_img(path, colors=545)
    assert img[:, 0, 0].tolist() == [2, 12, 22]
    with pytest.raises(ValueError, match="Cannot get a color"):
        ft.io.read_nd2_metadata(fake_nd2(names=("60x CY5", "60x DSRED")))


def test_read_nd2_frames_are_dax_ordered(fake_nd2):
    stack = ft.io.read_nd2(fake_nd2())
    assert stack.shape == (N_Z * N_C, N_Y, N_X)
    assert stack[:, 0, 0].tolist() == [1, 2, 11, 12, 21, 22]  # z-major, colors fastest
    assert ft.io.read_nd2(fake_nd2(), frames=[5, 0])[:, 0, 0].tolist() == [22, 1]
    with pytest.raises(ValueError, match="out of bounds"):
        ft.io.read_nd2(fake_nd2(), frames=[6])


def test_read_nd2_channel_index(fake_nd2):
    # metadata lists 640 first but stores it at C index 1, as Nd2Processer indexes by channel.index
    path = fake_nd2(names=("640", "730"), indices=(1, 0))
    img, attrs = ft.io.read_img(path, colors=640)
    assert img[:, 0, 0].tolist() == [2, 12, 22]


@pytest.mark.parametrize(
    "order,extra",
    [(("Z", "C", "Y", "X"), None), (("C", "Z", "Y", "X"), None), (("Z", "C", "Y", "X"), {"T": 1})],
)
def test_read_img_nd2(fake_nd2, order, extra):
    path = fake_nd2(order=order, extra=extra)
    img, attrs = ft.io.read_img(path)
    assert img.shape == (N_C, N_Z, N_Y, N_X)
    for z in range(N_Z):
        for c in range(N_C):
            assert np.all(img[c, z, 1:] == 10 * z + c + 1)
    img, attrs = ft.io.read_img(path, colors=640)
    assert img.shape == (N_Z, N_Y, N_X)
    assert img[:, 0, 0].tolist() == [2, 12, 22]
    img, attrs = ft.io.read_img(path, colors=[730], z_slices=[2])
    assert np.all(img[1:] == 21)
    assert attrs["z_offsets"] == [2.0]


@pytest.mark.parametrize(
    "params,marker",
    [
        ({"flip_horizontal": True, "flip_vertical": False, "transpose": False}, (0, N_X - 2)),  # nikon_60x.json
        ({"flip_horizontal": True, "flip_vertical": True, "transpose": False}, (N_Y - 1, N_X - 2)),  # nikon.json
        ({"flip_horizontal": False, "flip_vertical": True, "transpose": True}, (N_X - 2, 0)),  # merscope01
    ],
)
def test_read_img_nd2_microscope_params(fake_nd2, tmp_path, params, marker):
    # Nd2Processer._transform_by_microscope_param: transpose, then flip_horizontal, then flip_vertical
    path = fake_nd2()
    expected = np.zeros((N_Y, N_X))
    expected[0, 1] = 1
    if params["transpose"]:
        expected = expected.T
    if params["flip_horizontal"]:
        expected = np.flip(expected, 1)
    if params["flip_vertical"]:
        expected = np.flip(expected, 0)
    assert tuple(np.argwhere(expected)[0]) == marker
    img, attrs = ft.io.read_img(path, colors=730, microscope_params=params)
    assert tuple(np.argwhere(img[0] == MARKER)[0]) == marker
    # the same from a json file set as the process default
    json_path = tmp_path / "scope.json"
    json_path.write_text(json.dumps(params))
    ft.io.set_microscope_params(json_path)
    img, attrs = ft.io.read_img(path, colors=730)
    assert tuple(np.argwhere(img[0] == MARKER)[0]) == marker
    ft.io.set_microscope_params(None)
    img, attrs = ft.io.read_img(path, colors=730)
    assert tuple(np.argwhere(img[0] == MARKER)[0]) == (0, 1)


def test_read_fov_nd2(fake_nd2, tmp_path):
    fake_nd2()
    channels = pd.DataFrame({"series": [0, 0], "color": [640, 730], "bit": ["b1", "b2"]})
    img, attrs = ft.io.read_fov(tmp_path, 0, channels=channels, file_pattern="Conv_Hyb{series}_{fov}.nd2")
    assert img.shape == (2, N_Z, N_Y, N_X)
    assert img[0, :, 0, 0].tolist() == [2, 12, 22]  # 640 first, as requested
    assert attrs["colors"] == [640, 730]
    img, attrs = ft.io.read_fov(
        tmp_path, 0, channels=channels, file_pattern="Conv_Hyb{series}_{fov}.nd2",
        microscope_params={"flip_horizontal": True},
    )
    assert img[0, 0, 0, N_X - 2] == MARKER


def test_cli_microscope_params(fake_nd2, tmp_path, monkeypatch):
    seen = {}

    def fake_mosaic(**kwargs):
        seen["kwargs"] = kwargs
        seen["params"] = ft.io.read._default_microscope_params

    json_path = tmp_path / "scope.json"
    json_path.write_text(json.dumps({"flip_horizontal": True}))
    monkeypatch.setattr(ft.scripts.mosaic_script, "mosaic", fake_mosaic)
    parser = ft.scripts.mosaic_script.get_parser()
    monkeypatch.setattr(ft.scripts.mosaic_script, "get_parser", lambda: _with_func(parser, fake_mosaic))
    monkeypatch.setattr(sys, "argv", ["fishtank", "mosaic", "-i", str(tmp_path), "-o", str(tmp_path / "m.tif"), "--microscope_params", str(json_path)])
    from fishtank.cli import main

    main()
    assert seen["params"] == {"flip_horizontal": True}
    assert "microscope_params" not in seen["kwargs"]


def _with_func(parser, func):
    parser.set_defaults(func=func)
    return parser


def test_read_nd2_refuses_positions(fake_nd2):
    with pytest.raises(ValueError, match="not supported"):
        ft.io.read_nd2_metadata(fake_nd2(extra={"P": 2}))


def test_read_nd2_repeated_colors(fake_nd2):
    with pytest.raises(ValueError, match="repeated colors"):
        ft.io.read_nd2_metadata(fake_nd2(names=("640", "640 bright")))
