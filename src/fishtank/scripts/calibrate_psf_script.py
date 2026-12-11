import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import fishtank as ft
from fishtank.decode import psf_mixture as pm

from ._utils import parse_bool, parse_index, parse_path


def get_parser():
    """Get parser for calibrate_psf script"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-i", "--input", type=parse_path, required=True, help="decode-psf output directory (pass 1)")
    parser.add_argument("-o", "--output", type=parse_path, default="calibration", help="Calibration directory")
    parser.add_argument("--fovs", type=parse_index, default=None, help="FOVs to use (default: all in the input)")
    parser.add_argument("--name", type=str, default=None, help="Codebook name (default: inferred from columns)")
    parser.add_argument(
        "--illumination", type=parse_bool, default=True, help="Fit per-color illumination maps from the molecules"
    )
    parser.add_argument("--kernel", type=parse_bool, default=True, help="Use the kernel measured on the molecules")
    parser.set_defaults(func=calibrate_psf)
    return parser


def _infer_name(columns) -> str:
    names = [c for c in columns if f"{c}_dist" in columns and f"{c}_intensity" in columns]
    if len(names) != 1:
        raise ValueError(f"Cannot infer the codebook name from the columns (candidates {names}); pass --name")
    return names[0]


def calibrate_psf(
    input: str | Path,
    output: str | Path = "calibration",
    fovs: list | None = None,
    name: str | None = None,
    illumination: bool = True,
    kernel: bool = True,
    **kwargs,
):
    """Pool a first decode-psf pass over a few FOVs into a calibration for the full run.

    fishtank calibrate-psf -i calib_spots -o calibration

    Run ``fishtank decode-psf`` on about 10 FOVs spread over the sample (default settings), then this, then
    ``decode-psf --calibration calibration`` on every FOV. Pooling makes the kernel, illumination and levels robust
    to single FOVs dominated by debris or with few molecules.

    FOVs whose decoy-estimated false-call rate is more than 3x the median (and above 2%), or with fewer than 100
    confident molecules, are left out. From the rest:

    * **kernel**: the median of the response kernels measured on isolated molecules in each FOV;
    * **ON levels**: per bit, the median over FOVs of its level relative to the other bits of its color, times the
      median level of the color; **OFF levels**: per bit, the median over FOVs of OFF / ON;
    * **amplitude**: the median amplitude of confident molecules in the central quarter of the image, so each FOV can
      fit its overall brightness;
    * **illumination**: per color, a smooth gain map fitted to the brightness of confident molecules (each ON bit's
      intensity over its FOV's ON level) against position, see :func:`fishtank.decode.psf_mixture.fit_illumination`.
      If pass 1 was itself illumination-corrected, the new map is the residual times the old one.

    Parameters
    ----------
    input
        decode-psf output directory with ``spots_{fov}.csv``, ``channels_{fov}.csv``, ``info_{fov}.json`` and
        ``codewords.csv``.
    output
        Calibration directory. Writes ``calibration.json``, ``illumination_{color}.npy``, ``calibration_fovs.csv`` and
        ``calibration.png``.
    fovs
        FOVs to use. Default: every FOV in ``input``.
    name
        Codebook name. Default: inferred from the spots columns.
    illumination
        Fit illumination maps.
    kernel
        Store the measured kernel (otherwise the full run uses its own ``--kernel_sigma`` or the default).
    """
    logger = logging.getLogger("calibrate_psf")
    logger.info(f"fishtank version: {ft.__version__}")
    input, output = Path(input), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    codewords = pd.read_csv(input / "codewords.csv", index_col=0)
    is_decoy_cw = codewords.pop("decoy").astype(bool)
    n_targets, n_decoys = int((~is_decoy_cw).sum()), int(is_decoy_cw.sum())
    if fovs is None:
        fovs = sorted(int(p.stem.split("_")[1]) for p in input.glob("info_*.json"))
    fovs = [int(f) for f in fovs]
    rows, spots, chans, infos = [], {}, {}, {}
    for fov in fovs:
        if not (input / f"info_{fov}.json").exists():
            logger.warning(f"FOV {fov}: no decode-psf output, skipped")
            continue
        with open(input / f"info_{fov}.json") as f:
            info = json.load(f)
        s = pd.read_csv(input / f"spots_{fov}.csv", low_memory=False)
        ch = pd.read_csv(input / f"channels_{fov}.csv").dropna(subset=["on_level"]).drop_duplicates("bit")
        name = name or _infer_name(s.columns)
        s["decoy"] = s["decoy"].astype(str) == "True"
        conf = s[(s[f"{name}_dist"] <= 0.5) & (s[f"{name}_intensity"] >= 0.2)]
        n_t, n_d = int((~conf.decoy).sum()), int(conf.decoy.sum())
        rows.append(
            {
                "fov": fov,
                "confident_targets": n_t,
                "confident_decoys": n_d,
                "est_false": n_d * n_targets / max(n_decoys, 1) / max(n_t, 1),
                "level_source": info.get("level_source"),
            }
        )
        spots[fov], chans[fov], infos[fov] = s, ch.set_index("bit"), info
    qc = pd.DataFrame(rows).set_index("fov")
    if len(qc) == 0:
        raise ValueError(f"No decode-psf output for FOVs {fovs} in {input}")
    med = qc.est_false.median()
    qc["used"] = (qc.confident_targets >= 100) & ~((qc.est_false > 3 * med) & (qc.est_false > 0.02))
    qc["used"] &= qc.level_source.isin(["bootstrap", "calibration"])
    use = list(qc.index[qc.used])
    for fov, r in qc[~qc.used].iterrows():
        logger.warning(
            f"FOV {fov} left out: {r.confident_targets} confident molecules, est. false {r.est_false:.1%} "
            f"(median {med:.1%}), levels {r.level_source}"
        )
    if len(use) < 2:
        raise ValueError(f"Only {len(use)} usable FOVs; decode more FOVs in pass 1")
    logger.info(f"Calibrating from {len(use)} FOVs: {use}")
    code_bits = list(codewords.columns)
    ch0 = chans[use[0]]
    colors = {b: int(ch0.loc[b, "color"]) for b in code_bits}

    # ON / OFF levels
    on = pd.DataFrame({f: chans[f].loc[code_bits, "on_level"] for f in use})
    off = pd.DataFrame({f: chans[f].loc[code_bits, "off_level"] / chans[f].loc[code_bits, "on_level"] for f in use})
    color_of = pd.Series(colors)
    color_med = on.groupby(color_of).median()  # color x FOV
    rel = on / color_med.loc[color_of.values].set_axis(on.index)
    on_cal = rel.median(axis=1) * color_of.map(color_med.median(axis=1))
    off_cal = off.median(axis=1).clip(0, 0.5)

    # amplitude of confident molecules in the image centre (anywhere if the centres are empty)
    shape = infos[use[0]]["image_shape"][-2:]
    confident = {
        f: ~spots[f].decoy & (spots[f][f"{name}_dist"] <= 0.5) & (spots[f][f"{name}_intensity"] >= 0.2) for f in use
    }
    central = {
        f: confident[f]
        & ((spots[f].y - shape[0] / 2).abs() < shape[0] / 4)
        & ((spots[f].x - shape[1] / 2).abs() < shape[1] / 4)
        for f in use
    }
    amps = np.concatenate([spots[f].loc[central[f], f"{name}_intensity"].values for f in use])
    if len(amps) < 20:
        logger.warning(f"Only {len(amps)} confident molecules in the image centres: using the whole images")
        amps = np.concatenate([spots[f].loc[confident[f], f"{name}_intensity"].values for f in use])
    if len(amps) == 0:
        raise ValueError("No confident target molecules in the calibration FOVs")
    amp_median = float(np.median(amps))

    # kernel
    measured = pd.DataFrame(
        [infos[f].get("kernel_measured") or [np.nan] * 3 for f in use], index=use, columns=["z", "y", "x"]
    ).astype(float)
    kernel_sigma = [round(float(v), 3) for v in measured.median()]
    if np.any(np.isnan(kernel_sigma)):
        logger.warning("Kernel could not be measured; the full run uses its --kernel_sigma or the default")
        kernel = False
    logger.info(f"Measured kernel (z, y, x): {kernel_sigma}")

    # illumination
    maps = {}
    if illumination:
        prev = {}
        for f in use:
            p = infos[f].get("illumination")
            if p:
                prev = {c: Path(p) / f"illumination_{c}.npy" for c in set(colors.values())}
                break
        cw = codewords.loc[:, code_bits].values > 0
        cw_index = {k: i for i, k in enumerate(codewords.index)}
        per_color = {c: ([], [], []) for c in set(colors.values())}
        for f in use:
            s = spots[f]
            s = s[~s.decoy & (s[f"{name}_dist"] <= 0.4) & (s[f"{name}_intensity"] >= 0.2)]
            code = cw[s[name].map(cw_index).values]
            for b, bit in enumerate(code_bits):
                m = code[:, b]
                ys, xs, vs = per_color[colors[bit]]
                ys.append(s.y.values[m])
                xs.append(s.x.values[m])
                vs.append(s[bit].values[m] / chans[f].loc[bit, "on_level"])
        for c, (ys, xs, vs) in per_color.items():
            g = pm.fit_illumination(np.concatenate(ys), np.concatenate(xs), np.concatenate(vs), tuple(shape))
            if c in prev and prev[c].exists():
                g = g * np.load(prev[c])
                g = (g / g.max()).astype(np.float32)
            np.save(output / f"illumination_{c}.npy", g)
            maps[c] = g
            logger.info(f"Illumination {c}: gain {g.min():.2f} (min) to 1 from {sum(len(v) for v in vs)} values")

    calib = {
        "fishtank_version": ft.__version__,
        "input": str(input),
        "fovs": use,
        "kernel_sigma": kernel_sigma if kernel else None,
        "kernel_per_fov": measured.round(3).to_dict(orient="index"),
        "illumination": bool(maps),
        "amp_median": amp_median,
        "image_shape": shape,
        "bits": {b: {"color": colors[b], "on": float(on_cal[b]), "off": float(off_cal[b])} for b in code_bits},
    }
    if not kernel:
        calib.pop("kernel_sigma")
    with open(output / "calibration.json", "w") as f:
        json.dump(calib, f, indent=1)
    qc.join(measured.add_prefix("kernel_")).to_csv(output / "calibration_fovs.csv")
    _plot(output / "calibration.png", maps, on, rel, measured, kernel_sigma)
    logger.info(f"Saved calibration to {output}")


def _plot(path, maps, on, rel, measured, kernel_sigma):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(len(maps), 1)
    fig, axes = plt.subplots(2, max(n, 2), figsize=(4.2 * max(n, 2), 7.5), layout="constrained")
    for ax, (c, g) in zip(axes[0], sorted(maps.items()), strict=False):
        im = ax.imshow(g[::8, ::8], vmin=0.3, vmax=1, cmap="magma")
        ax.set_title(f"Illumination {c} (min {g.min():.2f})")
        ax.set_axis_off()
    if maps:
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7)
    ax = axes[1, 0]
    ax.boxplot(rel.T.values, tick_labels=rel.index, showfliers=False)
    ax.set_title("ON level / color median, across FOVs")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax = axes[1, 1]
    for a, col in zip(["z", "y", "x"], ["#257de0", "#f47230", "#00b894"], strict=True):
        ax.plot(measured.index.astype(str), measured[a], "o", color=col, label=a)
    for v, col in zip(kernel_sigma, ["#257de0", "#f47230", "#00b894"], strict=True):
        ax.axhline(v, color=col, lw=1, ls="--")
    ax.set(title="Measured kernel sigma per FOV (px)", xlabel="FOV")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.legend(frameon=False)
    for ax in axes.flat[len(maps) :]:
        if not ax.has_data() and not ax.images:
            ax.set_axis_off()
    fig.savefig(path, dpi=110)
    plt.close(fig)
