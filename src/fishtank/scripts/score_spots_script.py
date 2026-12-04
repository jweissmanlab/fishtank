import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import fishtank as ft
from fishtank.decode import target_decoy as td

from ._utils import parse_bool, parse_index, parse_list, parse_path
from .calibrate_psf_script import _infer_name


def get_parser():
    """Get parser for score_spots script"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-i", "--input", type=parse_path, required=True, help="decode-psf output directory or a CSV of molecules"
    )
    parser.add_argument("-o", "--output", type=parse_path, default="scored_spots.csv", help="Output CSV")
    parser.add_argument(
        "--codewords", type=parse_path, default=None, help="codewords.csv from decode-psf (default: in the input dir)"
    )
    parser.add_argument("--fovs", type=parse_index, default=None, help="FOVs to read from an input directory")
    parser.add_argument("--name", type=str, default=None, help="Codebook name (default: inferred from columns)")
    parser.add_argument("--features", type=parse_list, default=None, help="Feature columns (default: see docs)")
    parser.add_argument("--extra_features", type=parse_list, default=None, help="Features added to the default ones")
    parser.add_argument("--model", type=str, default="boosting", choices=["boosting", "logistic"], help="Classifier")
    parser.add_argument(
        "--query", type=str, default=None, help="Score only molecules matching this pandas query, e.g. 'cell.notna()'"
    )
    parser.add_argument("--fdr", type=float, default=0.01, help="False-call rate for the summary and FOV QC")
    parser.add_argument("--filter", type=parse_bool, default=False, help="Write only target molecules with q <= --fdr")
    parser.set_defaults(func=score_spots)
    return parser


def _read(input, fovs, logger):
    input = Path(input)
    # only empty fields are missing: lineage-mark calls such as "None" (unedited) must stay strings
    read = {"low_memory": False, "keep_default_na": False, "na_values": [""]}
    if input.is_file():
        return pd.read_csv(input, **read)
    files = sorted(input.glob("spots_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
    if fovs is not None:
        fovs = {int(f) for f in fovs}
        files = [p for p in files if int(p.stem.split("_")[1]) in fovs]
    if not files:
        raise FileNotFoundError(f"No spots_*.csv files in {input}")
    logger.info(f"Reading {len(files)} FOVs from {input}")
    return pd.concat([pd.read_csv(p, **read) for p in files], ignore_index=True)


def _fov_levels(input, fovs):
    """Per-FOV, per-color median ON level relative to the experiment median (from decode-psf channels files)."""
    input = Path(input)
    if input.is_file():
        return None, {}
    chans, infos = [], {}
    for p in input.glob("channels_*.csv"):
        fov = int(p.stem.split("_")[1])
        if fovs is not None and fov not in fovs:
            continue
        chans.append(pd.read_csv(p).dropna(subset=["on_level"]))
        q = input / f"info_{fov}.json"
        if q.exists():
            with open(q) as f:
                infos[fov] = json.load(f)
    if not chans:
        return None, infos
    ch = pd.concat(chans)
    lev = ch.groupby(["fov", "color"]).on_level.median().unstack()
    return lev / lev.median(), infos


def score_spots(
    input: str | Path,
    output: str | Path = "scored_spots.csv",
    codewords: str | Path | None = None,
    fovs: list | None = None,
    name: str | None = None,
    features: list | None = None,
    extra_features: list | None = None,
    model: str = "boosting",
    query: str | None = None,
    fdr: float = 0.01,
    filter: bool = False,
    **kwargs,
):
    """Score decoded molecules against decoys and give each a q-value (estimated false-call rate).

    fishtank score-spots -i spots -o scored_spots.csv

    Run once after ``decode-psf`` has finished on every FOV (it does not change the per-FOV jobs). A classifier of
    target vs decoy molecules on per-molecule features is cross-fitted by FOV (see
    :mod:`fishtank.decode.target_decoy`); its score ranks molecules and the decoys above each score estimate the
    false target calls. Filter the output with ``{name}_q <= 0.01`` (1% estimated false calls) instead of
    distance and intensity thresholds. It can also run on assigned molecules (one CSV), with ``--query`` to estimate
    the rate only among the molecules that will be used, e.g. those in cells.

    Also writes ``{output stem}_fovs.csv``: per FOV, the molecules kept at ``fdr``, the FOV's own estimated
    false-call rate, its color brightness relative to the experiment, and a ``flag`` column (empty = fine):
    ``false_calls`` (more than 3x the median FOV rate and above 2x ``fdr``), ``few_molecules`` (under 10% of the
    median FOV), ``brightness`` (a color more than 2x off the experiment median) or ``levels`` (decode-psf could not
    set the levels).

    Parameters
    ----------
    input
        decode-psf output directory (``spots_{fov}.csv``) or one CSV of molecules (e.g. after ``assign-spots``).
    output
        Output CSV: the molecules with ``{name}_score`` and ``{name}_q`` columns.
    codewords
        ``codewords.csv`` written by decode-psf (target and decoy codewords). Default: ``input/codewords.csv`` or, for
        a CSV input, ``codewords.csv`` next to it.
    fovs
        FOVs to read from an input directory. Default: all.
    name
        Codebook name. Default: inferred from the columns.
    features
        Feature columns; ``log_`` / ``log1p_`` prefixes take logs; ``{name}`` is the codebook name. Default:
        :data:`fishtank.decode.target_decoy.DEFAULT_FEATURES`, plus ``log_common`` when present.
    extra_features
        Features added to the default ones (e.g. ``HEK3_prob``).
    model
        ``boosting`` (gradient-boosted trees, monotonic in distance, amplitude, SNR and margin) or ``logistic``.
    query
        Only molecules matching this pandas query are scored (others get no q-value), e.g. ``cell.notna()``.
    fdr
        False-call rate for the summary and FOV QC.
    filter
        Write only target molecules with q-value <= ``fdr``.
    """
    logger = logging.getLogger("score_spots")
    logger.info(f"fishtank version: {ft.__version__}")
    input, output = Path(input), Path(output)
    df = _read(input, fovs, logger)
    if codewords is None:
        codewords = (input if input.is_dir() else input.parent) / "codewords.csv"
    if not Path(codewords).exists():
        raise FileNotFoundError(f"{codewords} not found: pass --codewords (written by decode-psf with --decoys)")
    cw = pd.read_csv(codewords, index_col=0)
    n_decoys = int(cw.decoy.astype(bool).sum())
    n_targets = len(cw) - n_decoys
    if n_decoys == 0:
        raise ValueError("No decoy codewords: run decode-psf with --decoys")
    name = name or _infer_name(df.columns)
    df["decoy"] = df["decoy"].astype(str) == "True"
    if features is None:
        features = list(td.DEFAULT_FEATURES) + (["log_common"] if "common" in df.columns else [])
    features = list(features) + list(extra_features or [])
    sel = np.ones(len(df), bool) if query is None else df.eval(query, engine="python").values.astype(bool)
    sub = df[sel]
    X, used = td.feature_matrix(sub, features, name)
    logger.info(
        f"Scoring {len(sub)} molecules ({int(sub.decoy.sum())} decoys; {n_targets} target and {n_decoys} decoy "
        f"codewords) with {model} on {used}"
    )
    groups = sub["fov"].values if "fov" in sub.columns else None
    scores = td.score(X, sub.decoy.values, groups, model=model, features=used)
    q = td.qvalues(scores, sub.decoy.values, n_targets, n_decoys)
    df[f"{name}_score"] = np.nan
    df[f"{name}_q"] = np.nan
    df.loc[sel, f"{name}_score"] = scores
    df.loc[sel, f"{name}_q"] = q
    for level in (0.001, 0.005, 0.01, 0.02, 0.05):
        keep = (q <= level) & ~sub.decoy.values
        logger.info(f"q <= {level}: {keep.sum()} target molecules")

    # per-FOV QC
    if "fov" in df.columns:
        fov_set = None if fovs is None else {int(f) for f in fovs}
        lev, infos = _fov_levels(input, fov_set)
        kept = sub[q <= fdr]
        g = kept.groupby("fov")
        qc = pd.DataFrame({"targets": g.decoy.apply(lambda d: int((~d).sum())), "decoys": g.decoy.sum()})
        qc = qc.reindex(sorted(df.fov.unique())).fillna(0)
        qc["est_false"] = qc.decoys * n_targets / n_decoys / qc.targets.clip(lower=1)
        if lev is not None:
            qc = qc.join(lev.add_prefix("brightness_"))
        med_false, med_n = qc.est_false.median(), qc.targets.median()
        flags = []
        for fov, r in qc.iterrows():
            f = []
            if r.est_false > 3 * med_false and r.est_false > 2 * fdr:
                f.append("false_calls")
            if r.targets < 0.1 * med_n:
                f.append("few_molecules")
            if lev is not None and fov in lev.index and ((lev.loc[fov] > 2) | (lev.loc[fov] < 0.5)).any():
                f.append("brightness")
            if infos.get(fov, {}).get("level_source") in ("none", "calibration (unadjusted)"):
                f.append("levels")
            flags.append(",".join(f))
        qc["flag"] = flags
        qc.index.name = "fov"
        qc_path = output.with_name(f"{output.stem}_fovs.csv")
        qc.to_csv(qc_path)
        for fov, r in qc[qc.flag != ""].iterrows():
            logger.warning(f"FOV {fov} flagged ({r.flag}): {int(r.targets)} molecules, est. false {r.est_false:.1%}")
        logger.info(f"FOV QC written to {qc_path}")
    if filter:
        df = df[(df[f"{name}_q"] <= fdr) & ~df.decoy]
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    logger.info(f"Saved {len(df)} molecules to {output}")
