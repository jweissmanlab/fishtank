import argparse
import logging
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import skimage as ski
from scipy.ndimage import median_filter

import fishtank as ft

from ._utils import parse_bool, parse_dict, parse_list, parse_path, parse_int_or_str, parse_index


class FOVLoggerAdapter(logging.LoggerAdapter):  # noqa: D101
    def process(self, msg, kwargs):  # noqa: D102
        fov_number = self.extra.get("fov", "Unknown FOV")
        return f"[FOV {fov_number}] {msg}", kwargs


def _get_filter(name, filter_args):
    """Get a filter function by name"""
    if name is None:
        return lambda x: x
    # fishtank first; getattr can also return a submodule (fishtank.filters.gaussian), so check it is a function
    for module in (ft.filters, ski.filters):
        f = getattr(module, name, None)
        if callable(f):
            return partial(f, **filter_args)
    raise ValueError(f"Filter {name} not found in fishtank.filters or skimage.filters")

def _remove_hot_pixels(img, size=3, ratio=5.0, sigma_floor=5.0):
    """Replace isolated hot/dead pixels with their local median before registration.

    Hot/defective camera pixels sit at FIXED detector positions, so they are identical
    in every series and dominate phase_cross_correlation -- pinning the estimated drift
    to [0, 0] when the (bead/fiducial) registration channel is dim. They are isolated
    single-pixel spikes whose value is far above the *local* median; a real fiducial
    bead spans several pixels (the PSF) and so sits on a bright neighborhood with a value
    close to its local median. That difference is what lets us drop hot pixels while
    leaving beads untouched.

    Why not just clip at a fixed maximum (e.g. value == dtype max)? A fixed cutoff is
    detector-specific and only catches FULLY SATURATED pixels; a hot pixel reading e.g.
    12000 on a ~100 background is just as disruptive but slips through. The local-median
    ratio test below is intensity-agnostic and catches saturated and sub-saturation hot
    pixels alike, without flagging a real (bright but spatially extended) bead.

    Parameters
    ----------
    img
        2D registration image (a single bead/fiducial frame).
    size
        Side length (pixels) of the square window for the local median. 3 isolates
        single-pixel spikes; larger windows also catch small clusters but risk eroding
        faint beads.
    ratio
        A pixel is flagged when its value exceeds ``ratio`` x its local median. Hot
        pixels sit on background, so this ratio is large (~10-600 observed); real bead
        cores sit on a bright neighborhood, so theirs is ~1-2. ratio=5 separates them.
    sigma_floor
        Also require the excess over the local median to exceed ``sigma_floor`` times the
        background-noise standard deviation. This stops faint noise blips on near-zero
        background (where the ratio alone can be large) from being flagged. Units: sigma.

    Returns
    -------
    Copy of ``img`` with hot pixels replaced by their local median (unchanged if none).
    """
    local_median = median_filter(img, size=size, mode="nearest").astype(np.float64)
    excess = img.astype(np.float64) - local_median  # height of each pixel above its neighbours

    # Robust background-noise scale from the spread of `excess`. MAD = median absolute
    # deviation; unlike the plain std it is not inflated by the few hot pixels / bead
    # edges we are hunting. For Gaussian noise sigma = 1.4826 * MAD, where
    # 1.4826 = 1 / norm.ppf(0.75) is the fixed factor converting MAD to a standard
    # deviation -- giving a hot-pixel-resistant estimate of the noise sigma.
    mad = float(np.median(np.abs(excess - np.median(excess))))
    noise_sigma = 1.4826 * mad

    # Hot pixel = isolated spike (value >> local median) that also clears the noise floor.
    hot = (img > ratio * np.maximum(local_median, 1.0)) & (excess > sigma_floor * noise_sigma)
    if hot.any():
        img = img.copy()
        img[hot] = local_median[hot].astype(img.dtype)
    return img


def _get_reg_img(img, reg_bit, reg_color, channels, reg_z_slice=None, z_drift=False, clip_pct=None):
    """Return the registration image and initialize the drift vector."""
    if reg_color is not None:
        reg_channel = channels.query("color == @reg_color")
        if reg_channel.empty:
            raise ValueError(f"Registration color {reg_color} not found in color usage")
        reg_bit = reg_channel.bit.values[0]
    reg_img = img[channels.bit == reg_bit]
    if reg_img.size == 0:
        raise ValueError(f"Registration bit {reg_bit} not found in image channels")
    if reg_z_slice is not None:
        reg_img = reg_img[:, reg_z_slice].max(axis=0)
    elif z_drift:
        reg_img = reg_img.max(axis=0)
    else:
        reg_img = reg_img.max(axis=(0, 1))
    reg_img = _remove_hot_pixels(reg_img)
    if clip_pct is not None:
        reg_img = np.minimum(reg_img / np.percentile(reg_img, clip_pct, axis=(-2, -1), keepdims=True), 1)
    return reg_img


def _load_reg_img(input, fov, series, reg_bit, reg_color, channels, file_pattern, reg_z_slice=None, z_drift=False, clip_pct=None):
    if reg_color is not None:
        reg_channel = channels.query("color == @reg_color & series == @series")
    else:
        reg_channel = channels.query("bit == @reg_bit & series == @series")
    if reg_channel.empty:
        raise ValueError(f"Registration color {reg_color} not found in color usage")
    reg_img = ft.io.read_fov(input, fov, channels=channels.query("series == @series & bit == @reg_bit"),
                             z_slices=reg_z_slice,file_pattern=file_pattern)[0]
    if reg_z_slice is None and not z_drift:
        reg_img = reg_img.max(axis=0)
    reg_img = _remove_hot_pixels(reg_img)
    if clip_pct is not None:
        reg_img = np.minimum(reg_img / np.percentile(reg_img, clip_pct, axis=(-2, -1), keepdims=True), 1)
    return reg_img


def _series_drift(reg_img, series_reg_img, normalization="phase"):
    """Integer drift that moves a series' registration image onto the reference one.

    ``normalization="none"`` (added by Claude, 2026-12-17): plain cross-correlation. Phase normalization
    whitens the spectrum, so a camera's fixed stripe pattern (identical in every frame, e.g. the Hamamatsu
    Fusion on the Nikon confocal) can outweigh sparse beads and pin the drift at 0.
    """
    norm = None if str(normalization).lower() == "none" else normalization
    shift = ski.registration.phase_cross_correlation(reg_img, series_reg_img, normalization=norm)[0]
    return np.rint(shift).astype(int)


def _filter_stack(filter, img):
    """Apply a 2D filter to each z-slice of a (Z, Y, X) image."""
    return ski.util.apply_parallel(filter, img, chunks=(1, img.shape[1], img.shape[2]), dtype=img.dtype, channel_axis=0)


class _NormalizedMax:
    """Running max projection of filtered channels, each normalized to a common intensity scale.

    Each (Z, Y, X) channel is filtered, divided by its ``pct`` percentile so every bit contributes
    on the same scale regardless of brightness, and max-projected into the running image. The final
    image is rescaled by the mean channel percentile so that ``spot_threshold`` stays in
    approximately the same intensity units as an unnormalized max projection.
    """

    def __init__(self, filter, pct):
        self.filter, self.pct, self.img, self.scales = filter, pct, None, []

    def add(self, channel_img):
        filtered = _filter_stack(self.filter, channel_img).astype(np.float32)
        scale = max(float(np.percentile(filtered[:, ::4, ::4], self.pct)), 1.0)
        self.scales.append(scale)
        filtered /= scale
        self.img = filtered if self.img is None else np.maximum(self.img, filtered)
        return scale

    def result(self):
        return self.img * float(np.mean(self.scales))


def get_parser():
    """Get parser for detect_spots script"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-i", "--input", type=parse_path, required=True, help="Image file directory")
    parser.add_argument("-f", "--fov", type=int, required=True, help="Field of view to process")
    parser.add_argument("--ref_series", type=parse_int_or_str, required=True, help="Reference series for drift correction")
    parser.add_argument("--common_bits", type=parse_list, required=True, help="Common bits used for spot detection")
    parser.add_argument("--reg_bit", type=str, default="beads", help="Bit used for series registration")
    parser.add_argument("-o", "--output", type=parse_path, default="spots", help="Output file path")
    parser.add_argument(
        "--file_pattern", type=str, default="{series}/Conv_zscan_{fov}.dax", help="Naming pattern for image files"
    )
    parser.add_argument("--color_usage", type=str, default="{input}/color_usage.csv", help="Path to color usage file")
    parser.add_argument("--filter", type=str, default=None, help="Filter to apply to the image")
    parser.add_argument(
        "--filter_args", type=parse_dict, default={}, help="Additional filter arguments (e.g., key1=val1,key2=val2)"
    )
    parser.add_argument("--spot_min_sigma", type=int, default=2, help="Minimum sigma for spot detection")
    parser.add_argument("--spot_max_sigma", type=int, default=20, help="Maximum sigma for spot detection")
    parser.add_argument(
        "--spot_threshold", type=int, default=1000, help="Minimum intensity threshold for spot detection"
    )
    parser.add_argument("--spot_radius", type=int, default=5, help="Spot radius for intensity quantification")
    parser.add_argument(
        "--exclude_bits",
        type=parse_list,
        default=["DAPI", "empty"],
        help="Bits to exclude from intensity quantification",
    )
    parser.add_argument(
        "--include_series",
        type=parse_list,
        default=None,
        help="Series to include in intensity quantification. None for all series",
    )
    parser.add_argument("--z_drift", type=parse_bool, default=False, help="Do drift correction in z")
    parser.add_argument("--max_drift", type=int, default=100, help="Maximum allowed drift between series")
    parser.add_argument(
        "--reg_min_intensity", type=int, default=1000, help="Minimum intensity for registration channel to consider drift valid"
    )
    parser.add_argument(
        "--reg_color", type=int, default=None, help="Color name for registration channel (overrides reg_bit if provided)"
    )
    parser.add_argument(
        "--reg_z_slice", type=int, default=None, help="Z slice to use for registration (overrides z_drift if provided)"
    )
    parser.add_argument(
        "--reg_clip_pct", type=float, default=None, help="Percentile to clip registration image intensities"
    )
    parser.add_argument(
        "--reg_normalization",
        type=str,
        default="phase",
        choices=["phase", "none"],
        help="Cross-correlation normalization for registration; 'none' if a camera fixed pattern pins drift at 0",
    )
    parser.add_argument(
        "--scale_factor", type=float, default=None, help="Factor to convert pixel coordinates to microns. If None, will use micron_per_pixel from image metadata"
    )
    parser.add_argument(
        "--z_slices",
        type=parse_index,
        default=None,
        help="Z-slices to use for segmentation (e.g., 1 or 1,2,3 or 1:20:5)",
    )
    parser.add_argument(
        "--common_norm",
        type=parse_bool,
        default=False,
        help="Filter and normalize each common bit before max projection so all bits contribute equally",
    )
    parser.add_argument(
        "--common_norm_pct", type=float, default=99.9, help="Percentile used to normalize common bits"
    )
    parser.add_argument(
        "--spot_z_radius",
        type=int,
        default=0,
        help="Number of z-slices above/below each spot to include in intensity quantification",
    )
    parser.add_argument(
        "--corrections",
        type=parse_path,
        default=None,
        help="Illumination corrections directory; applied to detection and quantified channels (not registration)",
    )
    parser.set_defaults(func=detect_spots)
    return parser


def detect_spots(
    input: str | Path,
    fov: int,
    ref_series: str | int,
    common_bits: list[str],
    reg_bit: str = "beads",
    output: str | Path = "spots",
    file_pattern: str = "{series}/Conv_zscan_{fov}.dax",
    color_usage: str = "{input}/color_usage.csv",
    filter: str = None,
    filter_args: dict = None,
    spot_min_sigma: int = 2,
    spot_max_sigma: int = 20,
    spot_threshold: int = 1000,
    spot_radius: int = 5,
    exclude_bits: list[str] = ["DAPI", "empty"],  # noqa: B006
    include_series: list[str] | None = None,
    z_drift: bool = False,
    max_drift: int = 100,
    reg_min_intensity: int = 1000,
    reg_color: int | None = None,
    reg_z_slice: int | None = None,
    reg_clip_pct: float | None = None,
    reg_normalization: str = "phase",
    scale_factor: float | None = None,
    z_slices: list[int] | slice | None = None,
    common_norm: bool = False,
    common_norm_pct: float = 99.9,
    spot_z_radius: int = 0,
    corrections: str | Path | None = None,
    **kwargs,
):
    """Detect spots in an image and quantify their intensity.

    fishtank detect-spots -i input -f 1 --ref_series H0M1 --common_bits DAPI,empty -o spots

    Parameters
    ----------
    input
        Image file directory.
    fov
        Field of view to process.
    ref_series
        Reference series for drift correction.
    common_bits
        Common bits used for spot detection.
    reg_bit
        Bit used for series registration.
    output
        Output file path.
    file_pattern
        Naming pattern for image files.
    color_usage
        Path to color usage file.
    filter
        Filter to apply to the image.
    filter_args
        Additional filter arguments.
    spot_min_sigma
        Minimum sigma for spot detection.
    spot_max_sigma
        Maximum sigma for spot detection.
    spot_threshold
        Minimum intensity threshold for spot detection.
    spot_radius
        Spot radius for intensity quantification.
    exclude_bits
        Bits to exclude from intensity quantification.
    include_series
        Series to include in intensity quantification.
    z_drift
        Do drift correction in z.
    max_drift
        Maximum allowed drift between series.
    reg_min_intensity
        Minimum intensity for registration channel to consider drift valid.
    reg_color
        Color name for registration channel (overrides reg_bit if provided).
    reg_z_slice
        Z slice to use for registration (overrides z_drift if provided).
    reg_clip_pct
        Percentile to clip registration image intensities.
    reg_normalization
        ``"phase"`` (default) or ``"none"``: normalization of the registration cross-correlation. Use ``"none"``
        when a camera fixed pattern pins the drift at 0 (added by Claude, 2026-12-17).
    scale_factor
        Factor to convert pixel coordinates to microns. If None, will use micron_per_pixel from image metadata.
    z_slices
        Z-slices to use for spot_detection (e.g., 1 or 1,2,3 or 1:20:5).
    common_norm
        If True, filter each common bit and normalize it by its ``common_norm_pct`` percentile before
        max projection. Useful when spots are detected from many bits with different brightness
        (e.g. barcode bits instead of / in addition to common bits).
    common_norm_pct
        Percentile used to normalize each common bit when ``common_norm`` is True.
    spot_z_radius
        Number of z-slices above and below each spot's z to include when quantifying intensities.
        0 (default) uses only the spot's z-slice.
    corrections
        Illumination corrections directory (fishtank.correct.illumination). Applied to the detection and
        quantified channels, not to the registration channel. None skips the correction (previous behavior).
    """
    # Setup
    logger = logging.getLogger("detect_spots")
    logger = FOVLoggerAdapter(logger, {"fov": fov})
    logger.info(f"fishtank version: {ft.__version__}")
    if "{input}" in color_usage:
        color_usage = color_usage.format(input=input)
    channels = ft.io.read_color_usage(color_usage)
    if include_series is not None:
        channels = channels[channels["series"].isin(include_series)]
    filter_name = filter
    filter = _get_filter(filter, filter_args)
    # Get reference image
    logger.info(f"Loading reference series {ref_series}")
    ref_channels = channels.query("series == @ref_series & bit not in @reg_bit and bit not in @exclude_bits")
    ref_img, ref_attr = ft.io.read_fov(input, fov, channels=ref_channels, file_pattern=file_pattern, z_slices=z_slices)
    if corrections is not None:  # added by Claude, 2026-10-15
        logger.info(f"Correcting illumination with {corrections}")
        ref_img = ft.correct.illumination(ref_img, ref_channels.color.values, corrections)
    # Warn if the requested scale_factor disagrees with the objective resolution in the XML metadata.
    xml_resolution = ref_attr.get("micron_per_pixel")
    if scale_factor is not None and xml_resolution is not None and not np.isclose(scale_factor, xml_resolution, atol=1e-4):
        logger.warning(
            f"Specified --scale_factor ({scale_factor}) does not match the objective resolution in the "
            f"XML metadata ({xml_resolution} micron/pixel). Using the specified value; "
            f"check that this is intended."
        )
    reg_img = _load_reg_img(input, fov, ref_series, reg_bit, reg_color, channels, file_pattern, reg_z_slice, z_drift, reg_clip_pct)
    current_drift = np.zeros(3, dtype=int) if z_drift else np.zeros(2, dtype=int)
    # Get common image
    if common_norm:
        logger.info(f"Getting normalized common bit max projection with {filter_name} filter")
        projector = _NormalizedMax(filter, common_norm_pct)
        common_channels = channels.query("bit in @common_bits and bit not in @exclude_bits")
        if len(common_channels) == 0:
            raise ValueError(f"--common_norm needs common bits; none of {common_bits} are imaged")
        for series, series_channels in common_channels.groupby("series", sort=False):
            if series == ref_series:
                ref_stack = ref_img if ref_img.ndim == 4 else ref_img[np.newaxis, ...]
                in_ref = ref_channels.bit.isin(series_channels.bit).values
                img = ref_stack[in_ref]
                series_channels = ref_channels[in_ref]
                drift = np.zeros(2, dtype=int)
            else:
                logger.info(f"Loading series {series}")
                img, _ = ft.io.read_fov(
                    input, fov, channels=series_channels, file_pattern=file_pattern, z_slices=z_slices
                )
                if corrections is not None:  # added by Claude, 2026-12-15 (common_norm branch)
                    img = ft.correct.illumination(img, series_channels.color.values, corrections)
                series_reg_img = _load_reg_img(
                    input, fov, series, reg_bit, reg_color, channels, file_pattern, reg_z_slice, z_drift, reg_clip_pct
                )
                drift = _series_drift(reg_img, series_reg_img, reg_normalization)
                logger.info(f"Series drift: {drift}")
            if img.ndim == 3:  # (Z, Y, X)
                img = img[np.newaxis, ...]
            img = np.roll(img, shift=drift[-2:], axis=(-2, -1))
            for bit, channel_img in zip(series_channels.bit, img, strict=True):
                scale = projector.add(channel_img)
                logger.info(f"Bit {bit} normalization scale: {scale:.1f}")
        common_img = projector.result()
        del ref_img
    else:
        if len(ref_channels.query("bit in @common_bits")) == len(common_bits):
            common_img = ref_img[ref_channels.bit.isin(common_bits)].squeeze()
            if common_img.ndim > 3: # (C, Z, Y, X)
                common_img = common_img.max(axis=0) # (Z, Y, X)
        else:
            common_img = []
            logger.info("Getting common bit max projection")
            for series, series_channels in channels.query("bit in @common_bits").groupby("series", sort=False):
                logger.info(f"Loading series {series}")
                img, _ = ft.io.read_fov(input, fov, channels=series_channels, file_pattern=file_pattern, z_slices=z_slices)
                if corrections is not None:  # added by Claude, 2026-10-15
                    img = ft.correct.illumination(img, series_channels.color.values, corrections)
                series_reg_img = _load_reg_img(input, fov, series, reg_bit, reg_color, channels, file_pattern, reg_z_slice, z_drift, reg_clip_pct)
                drift = _series_drift(reg_img, series_reg_img, reg_normalization)
                logger.info(f"Series drift: {drift}")
                img = np.roll(img, shift=drift[-2:], axis=(-2, -1))  # apply drift correction
                common_img.append(img.max(axis=0))  # (Z, Y, X)
            common_img = np.stack(common_img).max(axis=0)  # (Z, Y, X)
        del ref_img
        logger.info(f"Applying {filter_name} filter")
        common_img = ski.util.apply_parallel(
            filter, common_img, chunks=(1, common_img.shape[1], common_img.shape[2]), dtype=common_img.dtype, channel_axis=0
        )
    # Detect spots
    logger.info(f"Detecting spots with threshold {spot_threshold}")
    common_img = np.pad(common_img, ((1, 1), (0, 0), (0, 0)), mode="constant")  # pad z axis
    positions = ski.feature.blob_log(
        common_img.astype(float),
        min_sigma=spot_min_sigma,
        max_sigma=spot_max_sigma,
        threshold=spot_threshold,
        num_sigma=4,
    )
    logger.info(f"Detected {positions.shape[0]} spots")
    spots = pd.DataFrame(positions[:, :3].astype(int), columns=["z", "y", "x"])
    max_z = common_img.shape[0] - 1
    spots["z"] = (spots["z"] - 1).clip(0, max_z - 2)
    del common_img
    # Intensity quantification
    logger.info("Quantifying spot intensities")
    filtered_channels = channels.query("bit not in @exclude_bits and bit not in @reg_bit").copy()
    for series, series_channels in filtered_channels.groupby("series", sort=False):
        # Read series image
        logger.info(f"Loading series {series}")
        img, series_attr = ft.io.read_fov(input, fov, channels=series_channels, file_pattern=file_pattern, z_slices=z_slices)
        if img.ndim == 3:  # (Z, Y, X)
            img = img[np.newaxis, ...]
        if corrections is not None:  # added by Claude, 2026-10-15
            img = ft.correct.illumination(img, series_channels.color.values, corrections)
        channel_max = img.max(axis=(1, 2, 3))
        filtered_channels.loc[filtered_channels.series == series, "max_intensity"] = channel_max
        # Get the drift
        series_reg_img = _load_reg_img(input, fov, series, reg_bit, reg_color, channels, file_pattern, reg_z_slice, z_drift, reg_clip_pct)
        drift = _series_drift(reg_img, series_reg_img, reg_normalization)
        if z_drift:
            if np.abs(drift[0] - current_drift[0]) > 3:
                logger.warning(f"Large z drift detected: {drift[0]}. Using previous z drift: {current_drift[0]}")
                drift[0] = current_drift[0]
        if np.sum(np.abs(drift - current_drift)) > max_drift:
            logger.warning(f"Large drift detected: {drift}. Using previous drift: {current_drift}")
            drift = current_drift
        if np.max(series_reg_img) < reg_min_intensity:
            logger.warning(
                f"Low intensity for registration channel: {np.max(series_reg_img)}. Using previous drift: {current_drift}"
            )
            drift = current_drift
        current_drift = drift
        logger.info(f"Series drift: {drift}")
        filtered_channels.loc[filtered_channels.series == series, "x_drift"] = drift[-1]
        filtered_channels.loc[filtered_channels.series == series, "y_drift"] = drift[-2]
        if z_drift:
            filtered_channels.loc[filtered_channels.series == series, "z_drift"] = drift[0]
        # Filter the image
        logger.info(f"Applying {filter_name} filter")
        for i in range(img.shape[0]):
            img[i] = ski.util.apply_parallel(
                filter, img[i], chunks=(1, img.shape[-2], img.shape[-1]), dtype=img.dtype, channel_axis=0
            )
        # Check step size in z
        ref_step = ref_attr["z_offsets"][1] - ref_attr["z_offsets"][0]
        series_step = series_attr["z_offsets"][1] - series_attr["z_offsets"][0]
        if ref_step != series_step:
            step_ratio = ref_step / series_step
            logger.warning(f"Reference z step ({ref_step} microns) is different from series z step ({series_step} microns)."
            f" Z coordinates will be scaled by step ratio {step_ratio:.2f} to match reference step.")
            z = np.rint(spots.z * step_ratio).astype(int)
        else:
            z = (spots.z if not z_drift else spots.z - drift[0])
        z = np.clip(z,0, max_z)
        # Get spot intensities
        logger.info("Getting spot intensities")
        spots[series_channels.bit] = ft.decode.spot_intensities(
            img, spots.x - drift[-1], spots.y - drift[-2], z, spot_radius, z_radius=spot_z_radius
        )
    # Clean up
    spots = spots.dropna().copy()
    if scale_factor is not None:
        ref_attr["micron_per_pixel"] = scale_factor
    spots["global_x"] = spots["x"] * ref_attr["micron_per_pixel"] + ref_attr["stage_position"][0]
    spots["global_y"] = spots["y"] * ref_attr["micron_per_pixel"] + ref_attr["stage_position"][1]
    spots["global_z"] = spots["z"].apply(lambda x: ref_attr["z_offsets"][x])
    spots["spot"] = spots.reset_index().index.values
    spots["fov"] = fov
    col_order = ["fov", "spot", "x", "y", "z", "global_x", "global_y", "global_z"]
    col_order = col_order + [x for x in spots.columns if x not in col_order]
    spots = spots[col_order]
    filtered_channels["fov"] = fov
    # Save results
    logger.info(f"Saving results in {output}")
    output.mkdir(parents=True, exist_ok=True)
    spots.to_csv(output / f"spots_{fov}.csv", index=False)
    filtered_channels.to_csv(output / f"channels_{fov}.csv", index=False)
    logger.info("Done")
