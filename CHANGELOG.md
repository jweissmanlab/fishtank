# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Added

- `fishtank decode-psf` (`fishtank.decode.psf_mixture`): detects and decodes barcoded molecules by fitting a mixture of point spread functions, replacing `detect-spots` + `decode-spots` for lineage amplicons. Molecules are found on the barcode bits themselves (common bits are not needed), fitted brightest-first with each fitted molecule subtracted, and every other bit (e.g. lineage marks) is read with joint non-negative amplitudes, so crowded molecules do not borrow each other's signal. Each series is read once and registered in 3D on the bead channel. Per-bit ON and OFF levels are modeled (`--model_off`): the OFF level is the signal every molecule leaves in bits it does not have, e.g. readout signal that accumulates on every amplicon over the rounds. Decoys (`--decoys`, 64 off-whitelist codewords by default) are decoded alongside the targets; they estimate false calls, and each molecule's local decoy rate weights the level estimates so debris that matches a codeword does not drag them. Same-codeword duplicates are merged (`--merge_radius`), candidates must exceed the FOV background by `--cand_snr` noise units, and the response kernel is measured on isolated molecules. Each FOV writes its molecules (with `intBC_margin`, the distance to the second-nearest codeword minus the nearest), its levels and an `info_{fov}.json` with the kernel, thresholds and counts; `codewords.csv` lists the target and decoy codewords. A FOV without molecules writes empty output. `--method pixel` runs pixel decoding through the same pipeline for comparison. About 4-7 min per 2304x2304x30 FOV with 17 rounds on 8 CPUs, against about 25 min for `detect-spots` + `decode-spots`.
- `fishtank calibrate-psf` and `fishtank decode-psf --calibration`: run decode-psf on about 10 FOVs, pool them into a calibration, then decode every FOV with it. The calibration holds the measured kernel, per-color illumination maps fitted to molecule brightness, and per-bit ON/OFF levels (medians over FOVs); FOVs with high decoy rates or few molecules are left out. Each FOV then fits only its overall brightness (bounded to 0.4-2.5x) and per-bit deviations shrunk towards its color. No sample-specific settings are needed; `--kernel_sigma`, `--illumination DIR` (per-color gain maps) and `--common_bits` (set levels only from molecules that carry the common readouts) remain as overrides.
- `fishtank score-spots` (`fishtank.decode.target_decoy`): gives every decoded molecule a q-value, the estimated false-call rate at which it is kept, from the decoy codewords. A classifier of target vs decoy molecules (gradient-boosted trees, monotonic in distance, amplitude, SNR and codeword margin; `--model logistic` for logistic regression) is cross-fitted by FOV. Filter at `intBC_q <= 0.01` instead of choosing distance and intensity cut-offs per sample. It runs once after all FOVs, so per-FOV jobs are unchanged, and also on assigned molecules, with `--query` to estimate the rate among the molecules that will be used (e.g. those in cells). It writes a per-FOV QC table that flags FOVs with high false calls, few molecules, off brightness or unset levels.
- `templates/decode_psf.slurm`: calibration pass, calibrate-psf, full run and score-spots, chained with dependencies.
- `detect-spots --common_norm` filters and normalizes each common bit (at `--common_norm_pct`) before the max projection, so every bit contributes equally, and `--spot_z_radius` includes that many z-slices above and below each spot in its intensities.

- Support for reading Nikon `.nd2` files via `read_nd2` and `read_nd2_metadata`, wired into `read_img`/`read_fov` (e.g. `--file_pattern Conv_Hyb{series}_{fov}.nd2`), following ChromAn's `Nd2Processer`. No `.xml` is needed: colors are the wavelength in each channel name (first 3-digit number, e.g. `730` or `60x 730`; dye names such as `60x CY5` fall back to the laser line in the NIS description, e.g. 640), z offsets the nd2 Z coordinates, and pixel size and stage position come from the file. The scope orientation comes from a MERlin microscope json (e.g. `nikon_60x.json`): pass `microscope_params` to `read_img`/`read_fov`, call `set_microscope_params`, or give `--microscope_params` to `cellpose`, `detect-spots`, `decode-psf`, `align-experiments` and `mosaic`; without it no flip or transpose is applied. Frames are numbered z-plane by z-plane as in `.dax`, so frame tables work the same way, and only the planes holding the requested colors are read. Files with several positions or time points are refused. Needs the optional `nd2` package (`pip install fishtank[nd2]`).
- Support for reading `.zarr` movies via a new `read_zarr` function, wired into `read_img`/`read_fov`. Reads the Zhuang-lab HAL / `storm-control` Zarr format (a directory store with a single `(F, Y, X)` uint16 array named `data`) and returns frames in the same orientation as `.dax`.

### Changed

- `masks_to_polygons` traces each cell on its bounding box instead of scanning the whole volume per cell. Output is unchanged; about 9x faster on a 300-cell 3D volume.
- `fix_overlaps` splits polygons per cell with one `groupby` and takes the next overlap edge without listing or counting all edges each step. Output is unchanged; on a median LT056 edge tile (102,001 rows, 4,272 cells) it takes 54% of the previous time.

### Fixes

- `fishtank cellpose` with `gpu=True` raises `RuntimeError` when no working CUDA or MPS device is found, instead of silently running on the CPU while holding the GPU.
- `determine_fov_format` raises `FileNotFoundError` instead of `ValueError` when no file matches, so a missing image is reported the same way whether or not the pattern fixes the FOV width.
- `decode-spots` drops spots with NaN intensities in the decoding bits before decoding (one NaN made every normalized intensity NaN), and raises a clear error when a decoding bit has no intensity column.
- Boolean script flags (`cellpose --gpu/--do_3D/--clear_border`, `aggregate-polygons --save_union/--flip_*`, `align-experiments --skip_fine`, `assign-spots --map_z`) used `type=bool`, so `False` turned them on. They now use `parse_bool`, which also raises on values that are not true/false, 1/0, yes/no, t/f or y/n instead of reading them as `False`.
- `detect-spots --filter` with an skimage filter name (e.g. `gaussian`) no longer fails: the arguments were applied with `**` to the function instead of passed to it, and `gaussian` resolved to the `fishtank.filters.gaussian` module instead of `skimage.filters.gaussian`.
- `detect-spots --z_drift true` with common bits in several series shifts each series by its (y, x) drift; it applied the (z, y) drift to the (y, x) axes.

## [0.3.7]

### Fixes

- Fix `IndexError` when reading ImageJ hyperstacks stored as a single physical TIFF page (e.g. contiguous multi-frame files from some microscope acquisitions). Falls back to `tif.asarray()` when `tif.pages` has fewer entries than the requested frame index.

## [0.1.1]

### Added

### Changed

-  Strategy is now optional for decode_spots

### Fixes

- aggregate_polygons now works when no FOVs overlap

## [0.1.0]

### Added

-   Support for Zhuang lab XML format
-   Switched to Cellpose>=4.0.0 to use SAM model

### Changed

-  "nuclei" and "cyto" models are no longer supported, use "cpsam" instead

### Fixes

## [0.0.1]

### Added

-   Basic tool, preprocessing and plotting functions
