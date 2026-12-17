import json
import os
import pathlib
import re
from xml.etree import ElementTree as xml

import numpy as np
import pandas as pd
import skimage as ski
import tifffile as tiff
import zarr
from tqdm.auto import tqdm

from fishtank.utils import create_mosaic, determine_fov_format


def _xml_to_dict(element):
    """Convert xml element to dictionary."""
    if len(element) == 0:
        return element.text
    return {child.tag: _xml_to_dict(child) for child in element}


def read_xml(path: str | pathlib.Path, parse: bool = True, parse_colors: bool = True) -> dict:
    """Read MERFISH formatted xml file.

    Parameters
    ----------
    path
        Path to xml file.
    parse
        If True, parse relevant fields.
    parse_colors
        If True, parse color and frame metadata from the shutter configuration
        string and include ``colors`` and ``frames_per_color`` in the returned
        dict.  Set to False when a frame table will supply color metadata
        instead, to avoid errors from non-standard shutter filenames.

    Returns
    -------
    attrs
        a dictionary of image attributes.
    """
    tree = _xml_to_dict(xml.parse(path).getroot())
    if parse is False:
        return tree
    attrs = {}
    attrs["objective"] = tree["mosaic"]["objective"]
    attrs["micron_per_pixel"] = float(tree["mosaic"][attrs["objective"]].split(",")[1])
    for key in ["flip_horizontal", "flip_vertical", "transpose"]:
        attrs[key] = tree["mosaic"][key] == "True"
    attrs["x_pixels"] = int(tree["camera1"]["x_pixels"])
    attrs["y_pixels"] = int(tree["camera1"]["y_pixels"])
    attrs["stage_position"] = [float(i) for i in tree["acquisition"]["stage_position"].split(",")]
    frames = int(tree["acquisition"]["number_frames"])
    attrs["number_frames"] = frames
    z_offsets = []
    z_positions = []
    for z_offset in tree["focuslock"]["hardware_z_scan"]["z_offsets"].split(","):
        z_positions.append(float(z_offset))
        if float(z_offset) not in z_offsets:
            z_offsets.append(float(z_offset))
    attrs["z_offsets"] = z_offsets
    attrs["z_positions"] = z_positions
    if parse_colors:
        shutters_str = tree["illumination"]["shutters"]
        # Pattern 1: shutter[_config]_488_560_650_s... (underscore-delimited digit list)
        m = re.search(r"shutter(?:_config)?_([\d_]+)_s", shutters_str)
        if m:
            colors_str = m.group(1)
            attrs["colors"] = list(map(int, colors_str.split("_")))
            attrs["frames_per_color"] = [frames // len(attrs["colors"]) for _ in attrs["colors"]]
        else:
            # Pattern 2: 488f1-650f25-750f25 (each color followed by its frame count)
            color_frame_matches = re.findall(r"(\d+)f(\d+)", shutters_str)
            if color_frame_matches:
                attrs["colors"] = [int(c) for c, _ in color_frame_matches]
                attrs["frames_per_color"] = [int(f) for _, f in color_frame_matches]
            else:
                raise ValueError(f"Cannot parse colors from shutter string: {shutters_str}")
    return attrs


def list_fovs(path: str | pathlib.Path, file_pattern: str = "{series}/Conv_zscan_{fov}.dax") -> list:
    """List FOV files.

    Parameters
    ----------
    path
        Directory containing files.
    file_pattern
        Name pattern of files.

    Returns
    -------
    fovs
        a list of field of view numbers.
    """
    path = pathlib.Path(path)
    fovs = set()

    # List possible series
    if "{series}" in file_pattern:
        series_list = [d.name for d in path.iterdir() if d.is_dir()]
    else:
        series_list = [""]

    for series in series_list:
        file_pattern = re.sub(r"\{fov:[^}]+\}", "{fov}", file_pattern)
        fov_pattern = file_pattern.format(series=series, fov="*")
        prefix, suffix = fov_pattern.split("*")
        fov_files = list(path.glob(fov_pattern))
        for f in fov_files:
            fovs.add(int(str(f.relative_to(path))[len(prefix) : -len(suffix)]))
        if len(fovs) > 0:
            break

    return sorted(fovs)


def read_dax(
    path: str | pathlib.Path, frames: int | list = None, shape: tuple = (2304, 2304), dtype: str = "uint16"
) -> np.ndarray:
    """Read a MERFISH formatted dax file.

    Parameters
    ----------
    path
        Path to dax file.
    frames
        Indices of frames to read.
    shape
        Shape of a single frame.
    dtype
        Data type of the image.

    Returns
    -------
    img
        a numpy array with shape (F, Y, X) where F is the number of frames.
    """
    if frames is None:
        img = np.fromfile(path, dtype=dtype, count=-1)
        n_frames = len(img) // np.prod(shape)
        if len(img) % np.prod(shape) != 0:
            raise ValueError(f"Image size {len(img)} is not divisible by frame size {np.prod(shape)}")
    else:
        memmap = np.memmap(path, dtype=dtype, mode="r")
        if isinstance(frames, int):
            frames = [frames]
        try:
            img = np.array([memmap[frame * np.prod(shape) : (frame + 1) * np.prod(shape)] for frame in frames])
        except ValueError:
            raise ValueError(f"Frame indices {frames} are out of bounds")  # noqa: B904
        n_frames = len(frames)
    return img.reshape(n_frames, *shape)


def _open_zarr_array(path: str | pathlib.Path) -> zarr.Array:
    """Open the movie array inside a MERFISH ``.zarr`` store.

    HAL/storm-control write each acquisition as a Zarr *group* containing a single
    3D array named ``data``. This helper tolerates either that layout or a store
    whose root is already the array.

    Parameters
    ----------
    path
        Path to the ``.zarr`` store (a directory).

    Returns
    -------
    arr
        the ``zarr.Array`` holding the movie, without reading it into memory.
    """
    store = zarr.open(str(path), mode="r")
    # A group exposes keys(); if it contains "data" use that, otherwise assume the
    # opened object is itself the array.
    if hasattr(store, "keys") and "data" in store:
        return store["data"]
    return store


def read_zarr(path: str | pathlib.Path, frames: int | list = None) -> np.ndarray:
    """Read a MERFISH formatted zarr movie.

    Reads movies written in the Zhuang-lab HAL ``.zarr`` format (see the
    ``storm_control`` ``ZarrFile`` writer), i.e. a directory store containing a
    single 3D array named ``data`` with shape ``(F, Y, X)`` and dtype ``uint16``.
    Frames are the fastest-varying acquisition axis, exactly as for ``.dax``
    movies, so the returned array matches :func:`read_dax`.

    Parameters
    ----------
    path
        Path to zarr store (a directory ending in ``.zarr``).
    frames
        Indices of frames to read. If None, all frames are read.

    Returns
    -------
    img
        a numpy array with shape (F, Y, X) where F is the number of frames.
    """
    arr = _open_zarr_array(path)
    if frames is None:
        return np.asarray(arr[:])
    if isinstance(frames, int):
        frames = [frames]
    # The writer chunks along the frame axis (chunks=(1, Y, X)), so reading one
    # frame at a time hits exactly one chunk each. Looping (rather than fancy
    # indexing) also mirrors read_dax and supports arbitrary order / repeats.
    try:
        img = np.stack([np.asarray(arr[int(frame)]) for frame in frames])
    except IndexError:
        raise ValueError(f"Frame indices {frames} are out of bounds")  # noqa: B904
    return img


# ND2 support added by Claude, 2026-12-15. Follows ChromAn's file_io.nd2_process.Nd2Processer: channels are the
# first number in each channel name and are found by channel.index, z positions come from the nd2 Z coordinates,
# the stage position from SLxPictureMetadata, and the scope orientation (transpose, then flip_horizontal, then
# flip_vertical) from a MERlin microscope json (e.g. Weissman_MERFISH_Scripts/merlin_parameters/microscope/
# nikon_60x.json), as Nd2Processer._transform_by_microscope_param applies it. Axis handling and the optional
# import follow morgana.io.images.read_nd2.
_ND2_IMAGE_AXES = ("Z", "C", "Y", "X")
_default_microscope_params = None


def _import_nd2():
    try:
        import nd2
    except ImportError as err:  # pragma: no cover - optional dependency
        raise ImportError("reading .nd2 files needs the 'nd2' package: pip install fishtank[nd2]") from err
    return nd2


def _load_microscope_params(params: dict | str | pathlib.Path | None) -> dict | None:
    if params is None or isinstance(params, dict):
        return params
    with open(params) as f:
        return json.load(f)


def set_microscope_params(params: dict | str | pathlib.Path | None) -> None:
    """Set the microscope orientation used for ``.nd2`` files when ``read_img`` is not given one.

    Parameters
    ----------
    params
        A MERlin microscope json (path or dict) with ``transpose``, ``flip_horizontal`` and ``flip_vertical``,
        e.g. ``nikon_60x.json``. None goes back to no transform.
    """
    global _default_microscope_params
    _default_microscope_params = _load_microscope_params(params)


def _check_nd2_sizes(path: pathlib.Path, sizes: dict) -> None:
    """Raise if an nd2 file has axes other than Z, C, Y and X (e.g. several positions or time points)."""
    extra = {a: n for a, n in sizes.items() if a not in _ND2_IMAGE_AXES and n > 1}
    if extra:
        raise ValueError(f"{path}: nd2 axes {extra} are not supported; save one position and time point per file")


def _nd2_laser_lines(f) -> dict:
    """Active laser line (nm) of each channel, read from the NIS description text, keyed by channel name.

    Each plane block reads like ``Plane #1:\\n Name: 60x CY5 ... Line:6; ExW:640; Power:100.0; On``.
    Added by Claude, 2026-12-17, for channels named by dye (e.g. ``60x CY5``) with no excitation wavelength.
    """
    try:
        description = (getattr(f, "text_info", None) or {}).get("description", "") or ""
    except Exception:  # pragma: no cover - text_info parsing errors in old files
        return {}
    lines = {}
    for block in re.split(r"Plane #\d+:", description)[1:]:
        name = re.search(r"Name:\s*(.+)", block)
        active = re.findall(r"ExW:\s*([0-9]+)[^\n]*\bOn\b", block)
        if name and active:
            lines[name.group(1).strip()] = int(active[0])
    return lines


def _nd2_channels(f) -> tuple[list[int], list[int]]:
    """Colors and C-axis indices of an open nd2 file, as Nd2Processer._load_metadata reads them.

    The color is the first wavelength-like number (3 digits, 300-999) in the channel name, so ``"748"`` and
    ``"60x 748"`` give 748 while the ``60`` of ``60x`` and the ``5`` of ``CY5`` are skipped. Names without one
    (e.g. ``60x CY5``) fall back to the excitation wavelength, then to the active laser line in the NIS
    description. Changed by Claude, 2026-12-17: Nd2Processer takes the first number of any length.
    """
    channels = f.metadata.channels or []
    if not channels:
        return [0], [0]
    colors = []
    laser_lines = None
    for channel in channels:
        name = channel.channel.name or ""
        match = re.search(r"(?<![0-9])[3-9][0-9]{2}(?![0-9])", name)
        if match:
            colors.append(int(match.group()))
            continue
        if getattr(channel.channel, "excitationLambdaNm", None):
            colors.append(int(round(channel.channel.excitationLambdaNm)))
            continue
        if laser_lines is None:
            laser_lines = _nd2_laser_lines(f)
        if name.strip() in laser_lines:
            colors.append(laser_lines[name.strip()])
        else:
            raise ValueError(f"Cannot get a color from nd2 channel name {name!r}")
    return colors, [int(channel.channel.index) for channel in channels]


def read_nd2_metadata(path: str | pathlib.Path, microscope_params: dict | str | pathlib.Path | None = None) -> dict:
    """Read the attributes of a Nikon ``.nd2`` file in the form :func:`read_xml` returns them.

    Parameters
    ----------
    path
        Path to the ``.nd2`` file.
    microscope_params
        MERlin microscope json (path or dict) giving ``transpose``, ``flip_horizontal`` and ``flip_vertical``.
        None uses the one set with :func:`set_microscope_params`, else no transform.

    Returns
    -------
    attrs
        a dictionary with ``colors`` (the wavelength in each channel name, e.g. ``"730"`` -> 730, else the
        excitation or laser line, e.g. ``"60x CY5"`` -> 640),
        ``z_offsets`` (the nd2 Z coordinates in microns, starting at 0), ``micron_per_pixel``, ``x_pixels``,
        ``y_pixels``, ``stage_position`` (stage x, y in microns), ``number_frames`` and the orientation flags.
    """
    nd2 = _import_nd2()
    path = pathlib.Path(path)
    params = _load_microscope_params(microscope_params)
    if params is None:
        params = _default_microscope_params or {}
    with nd2.ND2File(str(path)) as f:
        sizes = dict(f.sizes)
        _check_nd2_sizes(path, sizes)
        colors, _ = _nd2_channels(f)
        n_z = sizes.get("Z", 1)
        try:  # Nd2Processer._FindChannelZpositions
            z_offsets = [float(z) for z in f._expand_coords()["Z"]]
        except (AttributeError, KeyError, TypeError):
            z_step = f.voxel_size().z if n_z > 1 else 0.0
            z_offsets = [i * z_step for i in range(n_z)]
        try:  # Nd2Processer._FindGlobalPosition
            pos = f.unstructured_metadata()["ImageMetadataSeqLV|0"]["SLxPictureMetadata"]
            stage_position = [
                float(next(v for k, v in pos.items() if "XPos" in k)),
                float(next(v for k, v in pos.items() if "YPos" in k)),
            ]
        except (AttributeError, KeyError, TypeError, StopIteration):
            stage = f.frame_metadata(0).channels[0].position.stagePositionUm
            stage_position = [float(stage.x), float(stage.y)]
        micron_per_pixel = float(f.voxel_size().x)
    if len(set(colors)) != len(colors):
        raise ValueError(f"{path}: nd2 channel names give repeated colors {colors}")
    if sizes.get("C", 1) != len(colors) or len(z_offsets) != n_z:
        raise ValueError(f"{path}: nd2 sizes {sizes} do not match {len(colors)} channels and {len(z_offsets)} z")
    return {
        "micron_per_pixel": micron_per_pixel,
        "flip_horizontal": bool(params.get("flip_horizontal", False)),
        "flip_vertical": bool(params.get("flip_vertical", False)),
        "transpose": bool(params.get("transpose", False)),
        "x_pixels": sizes["X"],
        "y_pixels": sizes["Y"],
        "stage_position": stage_position,
        "number_frames": n_z * len(colors),
        "z_offsets": z_offsets,
        "z_positions": [z for z in z_offsets for _ in colors],
        "colors": colors,
    }


def read_nd2(path: str | pathlib.Path, frames: int | list = None) -> np.ndarray:
    """Read frames of a Nikon ``.nd2`` file, without the microscope transform.

    Frames are numbered as in a HAL ``.dax`` movie, z-plane by z-plane with the colors of each plane in
    metadata channel order (frame ``z * n_colors + c``), which is the order :func:`read_img` and frame tables
    use. (morgana and MERlin number ``.nd2`` frames color by color instead.) Only the z-planes holding the
    requested frames are read from disk.

    Parameters
    ----------
    path
        Path to the ``.nd2`` file.
    frames
        Indices of frames to read. If None, all frames are read.

    Returns
    -------
    img
        a numpy array with shape (F, Y, X) where F is the number of frames.
    """
    nd2 = _import_nd2()
    path = pathlib.Path(path)
    with nd2.ND2File(str(path)) as f:
        sizes = dict(f.sizes)
        _check_nd2_sizes(path, sizes)
        _, channel_indices = _nd2_channels(f)
        arr = f.to_dask()
        axes = list(sizes)
        # drop singleton axes that are not Z, C, Y or X, then add missing Z/C and order as (Z, C, Y, X)
        arr = arr[tuple(slice(None) if a in _ND2_IMAGE_AXES else 0 for a in axes)]
        axes = [a for a in axes if a in _ND2_IMAGE_AXES]
        for a in ("Z", "C"):
            if a not in axes:
                arr = arr[np.newaxis]
                axes = [a, *axes]
        arr = arr.transpose([axes.index(a) for a in _ND2_IMAGE_AXES])
        if channel_indices != list(range(arr.shape[1])):
            arr = arr[:, channel_indices]  # metadata channel order, as Nd2Processer indexes by channel.index
        stack = arr.reshape(-1, *arr.shape[-2:])
        if frames is None:
            return np.asarray(stack.compute())
        if isinstance(frames, int):
            frames = [frames]
        frames = np.asarray(frames, dtype=int)
        if frames.size and (frames.min() < 0 or frames.max() >= stack.shape[0]):
            raise ValueError(f"Frame indices {frames.tolist()} are out of bounds")
        return np.asarray(stack[frames].compute())


def _reconstruct_sparse_frame_map(
    z_positions: list[float],
    color_order: np.ndarray,
    frames_per_color: list[int],
) -> tuple[list[float], np.ndarray, dict[tuple[int, int], int]]:
    """
    Interleaved acquisition reconstruction.

    Assumptions:
      - z_positions defines acquisition order; identical contiguous values form a z-run.
      - Within each z-run, frames are acquired in color_order, skipping colors whose
        remaining frame budget is 0.
      - frames_per_color gives TOTAL frames acquired for each color across the whole stack.
      - (color, z_index) appears at most once (one frame per color per z plane).
    """
    z_positions = list(map(float, z_positions))
    if len(frames_per_color) != len(color_order):
        raise ValueError(
            f"frames_per_color length ({len(frames_per_color)}) must match " f"number of colors ({len(color_order)})."
        )
    # Discard extra frames
    n_frames = np.sum(frames_per_color)
    z_positions = z_positions[:n_frames]
    if sum(frames_per_color) != n_frames:
        raise ValueError(
            f"Inconsistent metadata: sum(frames_per_color)={sum(frames_per_color)} " f"but len(z_positions)={n_frames}."
        )
    # Build z planes in acquisition order (by change points)
    z_planes: list[float] = []
    run_starts: list[int] = []
    last = object()
    for i, z in enumerate(z_positions):
        if z != last:
            z_planes.append(z)
            run_starts.append(i)
            last = z
    run_starts.append(n_frames)  # sentinel end

    remaining = [int(n) for n in frames_per_color]
    frame_colors = np.empty(n_frames, dtype=color_order.dtype)

    # Assign colors within each z-run, restarting scan each z plane
    for r in range(len(z_planes)):
        start = run_starts[r]
        end = run_starts[r + 1]
        run_len = end - start
        # build the sequence of colors that can still be acquired at this z plane
        available = [idx for idx, rem in enumerate(remaining) if rem > 0]
        if run_len > len(available):
            raise ValueError(
                f"Inconsistent metadata: z plane {r} requires {run_len} frames, "
                f"but only {len(available)} colors have remaining frames."
            )
        # Acquire in color_order, skipping exhausted colors
        write_i = start
        for ci in range(len(color_order)):
            if remaining[ci] <= 0:
                continue
            frame_colors[write_i] = color_order[ci]
            remaining[ci] -= 1
            write_i += 1
            if write_i == end:
                break
        if write_i != end:
            raise ValueError(
                f"Inconsistent metadata: did not fill z-run {r} " f"(filled {write_i-start} of {run_len})."
            )
    if any(rem != 0 for rem in remaining):
        raise ValueError("Inconsistent metadata: did not consume frames_per_color exactly.")
    # Map (color, z_index) -> frame_index
    z_index_of_plane = {z: idx for idx, z in enumerate(z_planes)}
    cz_to_frame: dict[tuple[int, int], int] = {}
    for i, (z, c) in enumerate(zip(z_positions, frame_colors, strict=False)):
        zi = z_index_of_plane[float(z)]
        key = (int(c), zi)
        if key in cz_to_frame:
            raise ValueError(f"Inconsistent metadata: multiple frames for color={int(c)} at z_index={zi}.")
        cz_to_frame[key] = i

    return z_planes, frame_colors, cz_to_frame


def _read_frame_table(path: str | pathlib.Path) -> tuple[np.ndarray, list[float], dict, int]:
    """Read a frame table CSV and build a (color, z_index) -> frame_index mapping.

    Parameters
    ----------
    path
        Path to frame table CSV with an index column (frame index) and columns 'color' and 'z'.
        Rows with NaN color are treated as blank frames and skipped.

    Returns
    -------
    color_order
        Unique colors in order of first appearance, as an integer array.
    z_offsets
        Unique z values in order of first appearance.
    cz_to_frame
        Dict mapping (color_int, z_index) to frame_index.
    n_rows
        Total number of rows in the table (including blank frames).
    """
    ft = pd.read_csv(path, index_col=0)
    n_rows = len(ft)
    ft = ft.dropna(subset=["color"])
    color_order = np.array(list(dict.fromkeys(ft["color"].astype(int).tolist())))
    z_offsets = list(dict.fromkeys(ft["z"].tolist()))
    z_index_of = {z: i for i, z in enumerate(z_offsets)}
    cz_to_frame: dict[tuple[int, int], int] = {}
    for frame_idx, row in ft.iterrows():
        c = int(row["color"])
        zi = z_index_of[float(row["z"])]
        cz_to_frame[(c, zi)] = int(frame_idx)
    return color_order, z_offsets, cz_to_frame, n_rows


def read_img(
    path: str | pathlib.Path,
    colors: int | str | list = None,
    z_slices: int | list = None,
    z_project: bool = False,
    shape: tuple = None,
    color_order: list = None,
    frames: str | pathlib.Path = None,
    plugin: str = None,
    microscope_params: dict | str | pathlib.Path = None,
    **plugin_args,
) -> tuple[np.ndarray, dict]:
    """Read image file.

    Parameters
    ----------
    path
        Image file path.
    colors
        List of color indices to read.
    z_slices
        List of z-slice indices to read.
    z_project
        If True, z-project the image.
    shape
        Shape of a single frame.
    color_order
        Order of colors in the image.
    frames
        Path to a frame table CSV specifying the color and z-position of each frame.
        The CSV must have an index column (frame index) and columns 'color' and 'z'.
        Rows with NaN color are treated as blank frames and skipped.
        When provided, overrides XML-based frame metadata for color/z mapping.
    plugin
        Name of skimage plugin used to load image if not dax format.
    microscope_params
        For ``.nd2`` files: MERlin microscope json (path or dict) with ``transpose``, ``flip_horizontal`` and
        ``flip_vertical``. None uses :func:`set_microscope_params`, else no transform.
    plugin_args
        Passed to the given plugin

    Returns
    -------
    img
        a numpy array, such that a gray image is (Y,X), a 3D gray image is (Z,Y,X), and 3D multi-channel image is (C,Z,Y,X).
    attrs
        a dictionary of image attributes.
    """
    # Setup
    path = pathlib.Path(path)
    suffix = path.suffix.lower()
    frame_indices = None
    z_max = None
    n_colors = 1
    # Check file exists
    if not path.exists():
        raise FileNotFoundError(f"File {path} does not exist")
    # Attempt to load attributes
    if os.path.exists(path.with_suffix(".xml")):
        attrs = read_xml(path.with_suffix(".xml"), parse_colors=(frames is None))
        if "x_pixels" in attrs.keys() and "y_pixels" in attrs.keys():
            shape = (attrs["x_pixels"], attrs["y_pixels"])
        if "z_offsets" in attrs.keys():
            z_max = len(attrs["z_offsets"])
        if "colors" in attrs.keys():
            color_order = np.array(attrs["colors"])
            n_colors = len(attrs["colors"])
    elif suffix == ".nd2":  # metadata is inside the file (added by Claude, 2026-12-15)
        attrs = read_nd2_metadata(path, microscope_params)
        z_max = len(attrs["z_offsets"])
        color_order = np.array(attrs["colors"])
        n_colors = len(color_order)
    else:
        attrs = {}
    # If frame table provided, override color/z metadata
    cz_to_frame = None
    if frames is not None:
        color_order_ft, z_offsets_ft, cz_to_frame, n_table_rows = _read_frame_table(frames)
        # Validate that the frame table covers exactly the frames in the image
        if "number_frames" in attrs:
            n_image_frames = attrs["number_frames"]
            if n_table_rows != n_image_frames:
                raise ValueError(
                    f"Frame table has {n_table_rows} rows but image has {n_image_frames} frames."
                )
        elif suffix == ".dax":
            try:
                img_flat = np.fromfile(path, dtype="uint16", count=-1)
                img_flat.reshape(n_table_rows, -1)
            except ValueError:
                raise ValueError(  # noqa: B904
                    f"Frame table has {n_table_rows} rows but image size {len(img_flat)} "
                    f"pixels is not divisible by {n_table_rows}."
                )
            del img_flat
        elif suffix == ".zarr":
            n_image_frames = _open_zarr_array(path).shape[0]
            if n_table_rows != n_image_frames:
                raise ValueError(
                    f"Frame table has {n_table_rows} rows but image has {n_image_frames} frames."
                )
        color_order = color_order_ft
        attrs["colors"] = color_order.tolist()
        attrs["z_offsets"] = z_offsets_ft
        z_max = len(z_offsets_ft)
        n_colors = len(color_order)
    # Process colors selection (values from color_order)
    if colors is not None:
        if color_order is None:
            raise ValueError("Cannot select colors without xml file or color_order specified")
        if isinstance(colors, int) or isinstance(colors, str):
            colors = [colors]
        attrs["colors"] = colors
        req_colors = np.array(colors).astype(np.array(color_order).dtype)
        if not np.all(np.isin(req_colors, np.array(color_order))):
            missing = np.setdiff1d(req_colors, np.array(color_order))
            raise ValueError(f"Color {missing} not found in image colors {np.array(color_order)}")
        colors_arr = req_colors
        color_slices = np.array([np.where(color_order == c)[0][0] for c in colors_arr])
        n_colors = len(colors_arr)
    else:
        colors_arr = np.array(color_order) if color_order is not None else None
    # Discard extra frames (XML-based only; skip when frame table is provided)
    frames_per_color = np.array(attrs.get("frames_per_color", []))
    if frames_per_color.size > 0 and cz_to_frame is None:
        attrs["z_positions"] = attrs["z_positions"][: np.sum(frames_per_color)]
        attrs["z_offsets"] = np.array(attrs["z_offsets"])[: np.max(frames_per_color)].tolist()
        z_max = len(attrs["z_offsets"])
    # Process z-slice selection
    if z_slices is not None:
        if z_max is None:
            raise ValueError("Cannot select z-slices without xml metadata file")
        if isinstance(z_slices, int):
            z_slices = [z_slices]
        z_slices = np.array(z_slices)
        attrs["z_offsets"] = np.array(attrs["z_offsets"])[z_slices].astype(float).tolist()
    # Determine whether to use the sparse/frame-table lookup path
    xml_sparse = frames_per_color.size > 0 and frames_per_color.min() != frames_per_color.max()
    is_sparse = xml_sparse or (cz_to_frame is not None)
    if is_sparse:
        if cz_to_frame is None:
            # XML-based sparse: reconstruct frame map
            z_planes, _, cz_to_frame = _reconstruct_sparse_frame_map(
                z_positions=attrs["z_positions"],
                color_order=np.array(color_order),
                frames_per_color=frames_per_color,
            )
            z_max = len(z_planes)
        # Intelligently infer the unspecified axis from cz_to_frame
        if z_slices is None and colors is not None:
            # Infer z_slices: indices where ALL specified colors have frames
            z_slices = np.array(
                sorted(zi for zi in range(z_max) if all((int(c), zi) in cz_to_frame for c in colors_arr)),
                dtype=int,
            )
            if len(z_slices) == 0:
                raise ValueError(
                    f"No z-slices exist where all specified colors {colors_arr.tolist()} have frames."
                )
            attrs["z_offsets"] = np.array(attrs["z_offsets"])[z_slices].astype(float).tolist()
        elif z_slices is not None and colors is None:
            # Infer colors: colors that have frames at ALL specified z-slices
            all_colors_in_map = list(dict.fromkeys(c for c, _ in cz_to_frame))
            colors_arr = np.array(
                [c for c in all_colors_in_map if all((c, int(zi)) in cz_to_frame for zi in z_slices)]
            )
            n_colors = len(colors_arr)
            if n_colors == 0:
                raise ValueError(
                    f"No colors have frames at all specified z-slices {z_slices.tolist()}."
                )
            attrs["colors"] = colors_arr.tolist()
        elif z_slices is None and colors is None:
            # Neither specified: error if ragged, otherwise load everything
            n_expected = len(color_order) * z_max if color_order is not None else 0
            if len(cz_to_frame) < n_expected:
                raise ValueError(
                    "This image has ragged (non-rectangular) color-by-z acquisition. "
                    "You must specify either 'colors' or 'z_slices' to read it."
                )
            z_slices = np.arange(z_max, dtype=int)
            if colors_arr is None:
                colors_arr = np.array(color_order)
                n_colors = len(colors_arr)
        # Both specified: build frame list and validate all pairs exist
        frames_list: list[int] = []
        missing_pairs: list[tuple[int, int]] = []
        for zi in z_slices.tolist():
            for c in colors_arr.tolist():
                key = (int(c), int(zi))
                if key not in cz_to_frame:
                    missing_pairs.append(key)
                else:
                    frames_list.append(cz_to_frame[key])
        if missing_pairs:
            by_color: dict[int, list[int]] = {}
            for c, zi in missing_pairs:
                by_color.setdefault(c, []).append(zi)
            detail = ", ".join(
                f"{c}: missing z_slices {sorted(set(zis))}"
                for c, zis in sorted(by_color.items(), key=lambda x: x[0])
            )
            raise ValueError(
                "Invalid (colors, z_slices) selection for this image. "
                f"Requested some color/z combinations that do not exist: {detail}."
            )
        frame_indices = np.array(frames_list, dtype=int)
        attrs["colors"] = colors_arr.tolist()
        n_colors = len(colors_arr)
        # Load image
        if suffix == ".dax":
            img = read_dax(path, shape=shape, frames=frame_indices, **plugin_args)
        elif suffix == ".zarr":
            img = read_zarr(path, frames=frame_indices)
        elif suffix == ".nd2":
            img = read_nd2(path, frames=frame_indices)
        else:
            raw = ski.io.imread(path, plugin=plugin, **plugin_args)
            img = raw[frame_indices]
    else:
        # Get frame indices for non-sparse (rectangular) case
        if z_slices is not None or colors is not None:
            frame_indices = np.arange(z_max * len(color_order)).reshape(z_max, len(color_order))
            if z_slices is not None:
                frame_indices = np.take(frame_indices, z_slices, axis=0)
            if colors is not None:
                frame_indices = np.take(frame_indices, color_slices, axis=1)
            frame_indices = frame_indices.flatten()
        else:
            frame_indices = np.arange(z_max * len(color_order)) if z_max is not None else None
        # Load image
        if suffix == ".dax":
            img = read_dax(path, shape=shape, frames=frame_indices, **plugin_args)
        elif suffix == ".zarr":
            img = read_zarr(path, frames=frame_indices)
        elif suffix == ".nd2":
            img = read_nd2(path, frames=frame_indices)
        elif suffix in [".tif", ".tiff"] and plugin is None:
            with tiff.TiffFile(path) as tif:
                pages = tif.pages
                if isinstance(frame_indices, list | tuple | np.ndarray):
                    if len(pages) <= max(frame_indices):
                        # ImageJ hyperstacks stored as a single physical page require
                        # asarray() to access virtual frames; pages[i] only sees page 0.
                        img = tif.asarray()[np.array(frame_indices)]
                    else:
                        img = np.stack([pages[i].asarray() for i in frame_indices])
                else:
                    img = pages[frame_indices].asarray()
            img = np.squeeze(img)
        else:
            img = ski.io.imread(path, plugin=plugin, **plugin_args)[frame_indices]
            img = np.squeeze(img)
    # Reshape image if necessary
    if n_colors > 1:
        img = np.reshape(img, (n_colors, img.shape[0] // n_colors, *img.shape[1:]), order="F")
    # Apply transpose and flip operations
    # .zarr movies store raw camera frames in the same layout as .dax (HAL writes
    # both), so they follow the dax transpose-then-flip ordering, not the tif one.
    if suffix in (".dax", ".zarr", ".nd2") and attrs.get("transpose", False):
        img = img.swapaxes(-1, -2)
    if attrs.get("flip_horizontal", False):
        img = np.flip(img, axis=-1)
    if attrs.get("flip_vertical", False):
        img = np.flip(img, axis=-2)
    if suffix not in (".dax", ".zarr", ".nd2") and attrs.get("transpose", False):  # transpose second for tif image
        img = img.swapaxes(-1, -2)
    # Z-project image if necessary
    if z_project:
        img = img.max(axis=-3)
    return img.squeeze(), attrs


def read_color_usage(path: str | pathlib.Path) -> pd.DataFrame:
    """Read MERFISH color usage file.

    Parameters
    ----------
    path
        Path to color usage csv file.

    Returns
    -------
    channels
        a DataFrame with columns "series", "color", and "bit" for each channel.
        If the CSV contains a "frames" column, the output also includes a "frames"
        column with the path to the frame table CSV for each series.
    """
    color_usage = pd.read_csv(path)
    color_usage = color_usage.rename(columns={color_usage.columns[0]: "series"})
    id_vars = ["series"] + (["frames"] if "frames" in color_usage.columns else [])
    channels = color_usage.melt(id_vars=id_vars, var_name="color", value_name="bit")
    channels["color_order"] = channels["color"].factorize()[0]
    channels["order"] = channels["series"].factorize()[0]
    channels = channels.sort_values(["order", "color_order"]).drop(columns=["color_order", "order"])
    channels = channels[~channels.bit.isna()].reset_index(drop=True)
    channels["color"] = channels["color"].astype(int)
    return channels


def read_fov(
    path: str | pathlib.Path,
    fov: int | str,
    series: int | str | list = None,
    colors: int | str | list = None,
    channels: pd.DataFrame = None,
    file_pattern: str = "{series}/Conv_zscan_{fov}.dax",
    z_slices: list = None,
    z_project: bool = False,
    ref_series: int | str = None,
    microscope_params: dict | str | pathlib.Path = None,
) -> tuple[np.ndarray, dict]:
    """Read FOV from MERFISH experiment.

    Parameters
    ----------
    path
        Path to image files.
    fov
        Field of view number.
    series
        List of series names to read.
    colors
        List of color indices to read.
    channels
        DataFrame with "series" and "color" columns specifying the channels to read.
    file_pattern
        Pattern for image files.
    z_slices
        List of z-slice indices to read.
    z_project
        If True, z-project the image.
    microscope_params
        For ``.nd2`` files: MERlin microscope json (path or dict) giving the orientation; see :func:`read_img`.

    Returns
    -------
    img
        a numpy array, such that a gray image is (Y,X), a 3D gray image is (Z,Y,X), and 3D multi-channel image is (C,Z,Y,X).
    attrs
        a dictionary of image attributes.
    """
    imgs = []
    attrs = []
    path = pathlib.Path(path)
    # Load images given list of series
    if series is not None:
        if isinstance(series, int) or isinstance(series, str):
            series = [series]
        if file_pattern != "{series}":
            file_pattern = determine_fov_format(path, fov=fov, series=series[0], file_pattern=file_pattern)
        for s in series:
            file = path / file_pattern.format(series=s, fov=fov).format(fov=fov)
            img, attr = read_img(
                file, z_slices=z_slices, z_project=z_project, colors=colors, microscope_params=microscope_params
            )
            imgs.append(img)
            attrs.append(attr)
    # Load images given channels df
    elif channels is not None:
        if colors is not None:
            channels = channels.query("color in @colors")
        if file_pattern != "{series}":
            file_pattern = determine_fov_format(
                path, fov=fov, series=channels["series"].values[0], file_pattern=file_pattern
            )
        for s, s_channels in channels.groupby("series", sort=False):
            file = path / file_pattern.format(series=s, fov=fov).format(fov=fov)
            frame_table = None
            if "frames" in s_channels.columns:
                ft_val = s_channels["frames"].iloc[0]
                if pd.notna(ft_val):
                    frame_table = ft_val
            img, attr = read_img(
                file,
                colors=s_channels["color"].values,
                z_slices=z_slices,
                z_project=z_project,
                frames=frame_table,
                microscope_params=microscope_params,
            )
            imgs.append(img)
            attrs.append(attr)
    # Reshape images
    if len(imgs) > 1:
        # read_img only returns a leading channel axis when a series has more than one color,
        # so give single-color series one before concatenating. Otherwise their z-planes get
        # glued together into a single axis.
        imgs = [
            img if len(attr.get("colors", [])) > 1 else img[np.newaxis, ...]
            for img, attr in zip(imgs, attrs, strict=True)
        ]
        imgs = np.concatenate(imgs, axis=0)
    else:
        imgs = imgs[0]
    # Update attributes
    if "colors" in attrs[0].keys():
        colors = [color for attr in attrs for color in attr["colors"]]
    else:
        colors = []
    if ref_series is not None:
        attrs = attrs[np.where(series == ref_series)[0][0]]
    else:
        attrs = attrs[0]
    attrs["colors"] = colors
    return imgs, attrs


def read_mosaic(
    path: str | pathlib.Path,
    series: str,
    colors: int | str | list = None,
    fovs: list = None,
    file_pattern: str = "{series}/Conv_zscan_{fov}.dax",
    z_slices: int | list = None,
    z_project: bool = False,
    downsample: int | bool = 4,
    filter: callable = None,
    filter_args: dict = None,
    microns_per_pixel: float | None = None,
    positions: dict | None = None,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read FOV images as a mosaic.

    Parameters
    ----------
    path
        Path to image files.
    series
        Name of a series to read
    colors
        List of color indices to read.
    fovs
        List of field of view numbers to read.
    file_pattern
        Naming pattern for image files.
    z_slices
        List of z-slice indices to read.
    z_project
        If True, z-project the image.
    downsample
        Factor to downsample the image by. If False, no downsampling is performed.
    filter
        Function to filter the images with.
    filter_args
        Arguments to pass to the filter function.
    positions
        Dict mapping FOV number to (x, y) stage position in microns. When provided,
        overrides the stage positions read from image metadata.
    flip_horizontal
        Flip each FOV image horizontally before stitching.
    flip_vertical
        Flip each FOV image vertically before stitching.

    Returns
    -------
    mosaic
        a numpy array image with all FOVs stitched together.
    bounds
        the total bounds in microns (x_min, y_min, x_max, y_max).
    """
    # Setup
    if filter_args is None:
        filter_args = {}
    if fovs is None:
        fovs = list_fovs(path, file_pattern=file_pattern)
    if isinstance(z_slices, int):
        z_slices = [z_slices]
    if colors is None and len(z_slices) > 1:
        raise ValueError("Must specify a single color when using multiple z slices")
    if downsample is False:
        downsample = 1
    if downsample is True:
        downsample = 4
    # Read images
    imgs = []
    stage_positions = []
    for fov in tqdm(fovs, desc=f"Reading mosaic {series}", unit="fov"):
        img, attrs = read_fov(
            path,
            series=series,
            fov=fov,
            colors=colors,
            z_slices=z_slices,
            z_project=z_project,
            file_pattern=file_pattern,
        )
        if downsample > 1:
            if len(img.shape) == 2:
                img = img[::downsample, ::downsample]
            elif len(img.shape) == 3:
                img = img[:, ::downsample, ::downsample]
        if flip_horizontal:
            img = np.flip(img, axis=-1)
        if flip_vertical:
            img = np.flip(img, axis=-2)
        if filter is not None:
            img = filter(img, **filter_args)
        imgs.append(img)
        stage_positions.append(positions[fov] if positions is not None else attrs["stage_position"])
        if (microns_per_pixel is None) and ("micron_per_pixel" in attrs.keys()):
            microns_per_pixel = attrs["micron_per_pixel"]
    # Create mosaic
    mosaic, bounds = create_mosaic(imgs, stage_positions, microns_per_pixel * downsample)
    return mosaic, bounds
