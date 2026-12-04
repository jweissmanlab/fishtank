"""Target-decoy scoring of decoded molecules: a score per molecule and q-values from decoy codewords.

Decoys are codewords that are not expected in the sample, decoded alongside the expected (target) codewords. Noise
and debris match decoys about as often per codeword as targets, so ``decoy calls x n_targets / n_decoys`` estimates
the false target calls above any threshold. A classifier of target vs decoy on per-molecule features (distance,
amplitude, ...) ranks molecules; it is cross-fitted by FOV so no molecule is scored by a model trained on it. The
features do not include the codeword, so the model cannot learn which decoys are common.
"""

import numpy as np
import pandas as pd

#: Default features (column templates; ``{name}`` is the codebook name). ``log_`` means log of the column,
#: ``log1p_`` log(1 + column). Missing columns are skipped.
DEFAULT_FEATURES = [
    "{name}_dist",
    "log_{name}_intensity",
    "log_{name}_snr",
    "{name}_margin",
    "log1p_overlap",
    "pass",
]

#: Expected direction of each feature (+1: higher means more likely real), used as monotonic constraints.
_DIRECTION = {"dist": -1, "intensity": 1, "snr": 1, "margin": 1, "common": 1}


def feature_matrix(df: pd.DataFrame, features: list, name: str = "intBC") -> tuple:
    """Build the feature matrix from columns of ``df``.

    Parameters
    ----------
    df
        Molecules.
    features
        Feature names: column names, optionally prefixed with ``log_`` or ``log1p_``; ``{name}`` is replaced by
        ``name``. Features whose column is missing are skipped.
    name
        Codebook name.

    Returns
    -------
    X
        a (N, F) float array (missing values replaced by the feature median).
    used
        the feature names used.
    """
    cols, used = [], []
    for f in features:
        f = f.format(name=name)
        tr, col = None, f
        for prefix in ("log1p_", "log_"):
            if f.startswith(prefix) and f not in df.columns:
                tr, col = prefix[:-1], f[len(prefix) :]
                break
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce").astype(float).values
        if tr == "log":
            v = np.log(np.clip(v, 1e-4, None))
        elif tr == "log1p":
            v = np.log1p(np.clip(v, 0, None))
        if np.all(np.isnan(v)):
            continue
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        cols.append(v)
        used.append(f)
    if not cols:
        raise ValueError(f"None of the features {features} are columns of the molecules")
    return np.stack(cols, axis=1), used


def _direction(feature: str) -> int:
    for key, d in _DIRECTION.items():
        if key in feature:
            return d
    return 0


def score(
    X: np.ndarray,
    is_decoy: np.ndarray,
    groups: np.ndarray | None = None,
    model: str = "boosting",
    features: list | None = None,
    n_folds: int = 5,
    seed: int = 0,
    train: np.ndarray | None = None,
) -> np.ndarray:
    """Cross-fitted score of each molecule being a target (higher = more likely real).

    Parameters
    ----------
    X
        A (N, F) feature matrix.
    is_decoy
        Whether each molecule was called as a decoy.
    groups
        Group of each molecule (e.g. FOV). Folds never split a group, so each molecule is scored by a model trained
        on other groups. With fewer than 2 groups, folds are random.
    model
        ``boosting`` (gradient-boosted trees with monotonic constraints on distance, amplitude, SNR and margin) or
        ``logistic`` (logistic regression on standardized features).
    features
        Feature names (for the monotonic constraints).
    n_folds
        Number of folds.
    seed
        Random seed.
    train
        Optional boolean mask of molecules used for training. Others are only scored (e.g. held-out decoys to check
        the false-call estimate).

    Returns
    -------
    scores
        a float array with one score per molecule (log-odds for ``logistic``, logit of the probability for
        ``boosting``).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.preprocessing import StandardScaler

    y = (~np.asarray(is_decoy, bool)).astype(int)
    n = len(y)
    out = np.full(n, np.nan)
    if y.min() == y.max():
        raise ValueError("Scoring needs both target and decoy molecules")
    if groups is not None and len(np.unique(groups)) >= 2:
        splitter = GroupKFold(n_splits=min(n_folds, len(np.unique(groups))))
        splits = splitter.split(X, y, groups)
    else:
        splits = KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X)
    mono = [_direction(f) for f in features] if features is not None else None
    train = np.ones(n, bool) if train is None else np.asarray(train, bool)
    for tr, te in splits:
        tr = tr[train[tr]]
        if len(tr) == 0 or y[tr].min() == y[tr].max():
            continue
        if model == "logistic":
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            out[te] = m.decision_function(sc.transform(X[te]))
        elif model == "boosting":
            w = np.where(y[tr] == 1, 0.5 / max(y[tr].mean(), 1e-9), 0.5 / max(1 - y[tr].mean(), 1e-9))
            m = HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.1,
                max_iter=200,
                min_samples_leaf=100,
                l2_regularization=1.0,
                monotonic_cst=mono,
                early_stopping=True,
                random_state=seed,
            ).fit(X[tr], y[tr], sample_weight=w)
            p = np.clip(m.predict_proba(X[te])[:, 1], 1e-9, 1 - 1e-9)
            out[te] = np.log(p / (1 - p))
        else:
            raise ValueError(f"Unknown model {model!r} (boosting or logistic)")
    return out


def qvalues(scores: np.ndarray, is_decoy: np.ndarray, n_targets: int, n_decoys: int) -> np.ndarray:
    """Target-decoy q-values: the lowest estimated false fraction of target calls at which each molecule is kept.

    At a score threshold the estimated false target calls are ``decoys above x n_targets / n_decoys`` and the
    estimated false fraction is that over the target calls above. The q-value of a molecule is the minimum
    estimated false fraction over all thresholds that keep it. Decoys get q-values too (for plotting); molecules
    with a nan score get nan.

    Parameters
    ----------
    scores
        One score per molecule (higher = more likely real).
    is_decoy
        Whether each molecule was called as a decoy.
    n_targets
        Number of target codewords decoded.
    n_decoys
        Number of decoy codewords decoded.

    Returns
    -------
    q
        a float array with one q-value per molecule.
    """
    scores = np.asarray(scores, float)
    is_decoy = np.asarray(is_decoy, bool)
    q = np.full(len(scores), np.nan)
    ok = np.nonzero(~np.isnan(scores))[0]
    if len(ok) == 0:
        return q
    order = ok[np.argsort(-scores[ok], kind="stable")]
    dec = is_decoy[order]
    n_dec = np.cumsum(dec) * n_targets / max(n_decoys, 1)
    n_tar = np.cumsum(~dec)
    fdr = np.minimum(n_dec / np.maximum(n_tar, 1), 1.0)
    # ties: every molecule with the same score shares the threshold at the last of them
    s = scores[order]
    last = np.r_[s[1:] != s[:-1], True]
    idx = np.searchsorted(np.nonzero(last)[0], np.arange(len(s)))
    fdr = fdr[np.nonzero(last)[0][idx]]
    q[order] = np.minimum.accumulate(fdr[::-1])[::-1]
    return q
