"""Decode barcoded molecules by fitting a mixture of point spread functions.

Each readout bit ``b`` (after background removal) is modelled as a sum of molecules, each a copy of the point spread
function ``g`` centred at the molecule, scaled by its amplitude ``a_j`` and by its codeword ``c_{k_j, b}``::

    Y_b(x) = sum_j a_j c_{k_j b} g(x - p_j) + noise

Filtering each bit with ``g`` (a matched filter) gives responses ``R_b``. A molecule adds
``a_j c_{k_j b} K(x - p_j)`` to them, where ``K`` is the response kernel. Molecules are then fitted greedily,
brightest first: at each local maximum of the summed response the current residual vector is assigned to its nearest
codeword, and the molecule's response is subtracted from its ON bits. A dim molecule next to a bright one is
therefore read after the bright one has been removed, and two different codewords in one blob are resolved.

Afterwards the amplitudes of every bit (barcode and others, e.g. lineage-mark bits) are re-estimated jointly:
the responses at the molecule positions satisfy ``R(p_i) = sum_j K(p_i - p_j) u_j``, which is solved with
non-negative least squares over each cluster of molecules whose kernels overlap. Overlapping molecules therefore
do not borrow each other's signal.
"""

import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _gauss1d(sigma: float) -> np.ndarray:
    radius = max(int(np.ceil(2.5 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def background(img: np.ndarray, sigma: float = 10.0, factor: int = 4) -> np.ndarray:
    """Smooth background of each (Y, X) plane: block-average by ``factor``, Gaussian blur, bilinear upsample.

    Equivalent to a Gaussian blur with standard deviation ``sigma`` for sigma >> factor, at a fraction of the cost.

    Parameters
    ----------
    img
        A (..., Y, X) image.
    sigma
        Standard deviation of the background blur in pixels.
    factor
        Downsampling factor.

    Returns
    -------
    background
        a float32 array with the shape of ``img``.
    """
    if not _HAS_TORCH:
        raise ImportError("psf_mixture filtering needs torch (pip install torch)")
    shape = img.shape
    Y, X = shape[-2:]
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).reshape(-1, 1, Y, X)
    small = torch.nn.functional.avg_pool2d(x, factor, ceil_mode=True)
    k = torch.from_numpy(_gauss1d(sigma / factor))
    r = len(k) // 2
    small = torch.nn.functional.pad(small, (r, r, r, r), mode="replicate")
    small = torch.nn.functional.conv2d(small, k.view(1, 1, -1, 1))
    small = torch.nn.functional.conv2d(small, k.view(1, 1, 1, -1))
    bg = torch.nn.functional.interpolate(small, size=(Y, X), mode="bilinear", align_corners=False)
    return bg.reshape(shape).numpy()


def highpass(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """Background-subtracted image clipped at zero (a fast unsharp mask), float32."""
    return np.clip(img.astype(np.float32) - background(img, sigma), 0, None)


def matched_filter(img: np.ndarray, sigma: tuple = (0.7, 1.5, 1.5)) -> np.ndarray:
    """Separable 3D Gaussian filter of a (C, Z, Y, X) or (Z, Y, X) image, float32.

    Uses the same truncation (2.5 sigma) and edge handling (nearest) as :func:`sample_matched`.
    """
    squeeze = img.ndim == 3
    if squeeze:
        img = img[np.newaxis]
    out = np.empty(img.shape, np.float32)
    for c in range(img.shape[0]):
        ndi.gaussian_filter(img[c].astype(np.float32, copy=False), sigma, output=out[c], mode="nearest", truncate=2.5)
    return out[0] if squeeze else out


def filter_stack(img: np.ndarray, bg_sigma: float = 10.0, sigma: tuple = (0.7, 1.5, 1.5), chunk: int = 4):
    """High-pass and matched-filter a (C, Z, Y, X) stack, a few channels at a time to bound memory."""
    out = np.empty(img.shape, np.float32)
    for i in range(0, img.shape[0], chunk):
        out[i : i + chunk] = matched_filter(highpass(img[i : i + chunk], bg_sigma), sigma)
    return out


def sample_matched(hp: np.ndarray, z: np.ndarray, y: np.ndarray, x: np.ndarray, sigma: tuple = (0.7, 1.5, 1.5)):
    """Matched-filter response of a (Z, Y, X) high-passed image at integer positions only.

    Gives the same values as ``matched_filter(hp)[z, y, x]`` without filtering the whole volume.
    """
    kz, ky, kx = (_gauss1d(s) if s > 0 else np.ones(1, np.float32) for s in sigma)
    if hp.dtype not in (np.float32, np.uint16):
        hp = hp.astype(np.float32)
    return _sample(hp, z.astype(np.int64), y.astype(np.int64), x.astype(np.int64), kz, ky, kx)


@nb.njit(cache=True, nogil=True)
def _sample(hp, z, y, x, kz, ky, kx):
    Z, Y, X = hp.shape
    rz, ry, rx = len(kz) // 2, len(ky) // 2, len(kx) // 2
    out = np.zeros(len(z), np.float32)
    for i in range(len(z)):
        s = 0.0
        for a in range(-rz, rz + 1):
            zz = min(max(z[i] + a, 0), Z - 1)
            for b in range(-ry, ry + 1):
                yy = min(max(y[i] + b, 0), Y - 1)
                w = kz[a + rz] * ky[b + ry]
                for c in range(-rx, rx + 1):
                    xx = min(max(x[i] + c, 0), X - 1)
                    s += w * kx[c + rx] * hp[zz, yy, xx]
        out[i] = s
    return out


def response_kernel(sigma: tuple = (1.5, 2.7, 2.7), radius: tuple = (4, 8, 8)) -> np.ndarray:
    """Peak-normalized Gaussian response of the matched filter to one molecule."""
    zz, yy, xx = np.mgrid[-radius[0] : radius[0] + 1, -radius[1] : radius[1] + 1, -radius[2] : radius[2] + 1]
    r2 = (zz / sigma[0]) ** 2 + (yy / sigma[1]) ** 2 + (xx / sigma[2]) ** 2
    return np.exp(-0.5 * r2).astype(np.float32)


@nb.njit(cache=True, nogil=True)
def _greedy(R, K, cz, cy, cx, U, T, on_idx, dthr, amin, magmin):
    B, Z, Y, X = R.shape
    rz, ry, rx = K.shape[0] // 2, K.shape[1] // 2, K.shape[2] // 2
    n = len(cz)
    acc = np.zeros(n, np.bool_)
    kk = np.full(n, -1, np.int32)
    dd = np.full(n, 9.0, np.float32)
    aa = np.zeros(n, np.float32)
    v = np.zeros(B, np.float32)
    w = on_idx.shape[1]
    for i in range(n):
        z, y, x = cz[i], cy[i], cx[i]
        mag = 0.0
        for b in range(B):
            v[b] = max(R[b, z, y, x], 0.0)
            mag += v[b] * v[b]
        mag = np.sqrt(mag)
        if mag < magmin:
            continue
        best, bk = -1.0, -1
        for k in range(U.shape[0]):
            s = 0.0
            for b in range(B):
                s += U[k, b] * v[b]
            if s > best:
                best, bk = s, k
        d = np.sqrt(max(2.0 - 2.0 * best / mag, 0.0))
        a = 0.0
        for j in range(w):
            a += v[on_idx[bk, j]]
        a /= w
        kk[i], dd[i], aa[i] = bk, d, a
        if d > dthr or a < amin:
            continue
        acc[i] = True
        for b in range(B):
            if T[bk, b] <= 0:
                continue
            amp = min(v[b], 2.0 * a * T[bk, b])
            for dz in range(-rz, rz + 1):
                zz = z + dz
                if zz < 0 or zz >= Z:
                    continue
                for dy in range(-ry, ry + 1):
                    yy = y + dy
                    if yy < 0 or yy >= Y:
                        continue
                    for dx in range(-rx, rx + 1):
                        xx = x + dx
                        if 0 <= xx < X:
                            R[b, zz, yy, xx] -= amp * K[dz + rz, dy + ry, dx + rx]
    return acc, kk, dd, aa


def _candidates(R, thr, size=(3, 5, 5)):
    T = np.clip(R, 0, None).sum(axis=0)
    mx = ndi.maximum_filter(T, size=size, mode="nearest")
    z, y, x = np.nonzero((T == mx) & (T > thr))
    order = np.argsort(-T[z, y, x], kind="stable")
    return z[order].astype(np.int64), y[order].astype(np.int64), x[order].astype(np.int64)


def greedy_decode(
    R: np.ndarray,
    codebook: np.ndarray,
    kernel_sigma: tuple = (1.5, 2.7, 2.7),
    passes: int = 2,
    cand_threshold: float = 1.0,
    max_dist: float = 1.0,
    min_amplitude: float = 0.1,
    min_magnitude: float = 0.3,
    off: np.ndarray | None = None,
) -> pd.DataFrame:
    """Fit molecules to normalized matched-filter responses by greedy peel-off.

    Parameters
    ----------
    R
        A (B, Z, Y, X) float32 array of normalized matched-filter responses, one per codebook bit. Modified in place
        (molecules are subtracted).
    codebook
        A (K, B) binary array. Every codeword must have the same Hamming weight.
    kernel_sigma
        Standard deviation (z, y, x) of the response kernel in pixels.
    passes
        Number of detect-and-subtract passes. Later passes find molecules hidden by brighter neighbours.
    cand_threshold
        Minimum summed response for a candidate position.
    max_dist
        Maximum Euclidean distance between the unit response vector and the unit codeword for a molecule to be
        accepted (and subtracted). Use a permissive value here and filter the output.
    min_amplitude
        Minimum mean ON-bit response for a molecule to be accepted.
    min_magnitude
        Minimum response vector norm for a candidate to be considered.
    off
        Optional per-bit OFF level relative to the ON level (length B). A molecule's expected response is 1 in its ON
        bits and ``off[b]`` in its OFF bits, e.g. when readout signal accumulates on every amplicon over the rounds
        (in one tissue sample, 16% of the ON level in round 1 rising to 30% by round 7 in the 637 channel). Default 0.

    Returns
    -------
    molecules
        a DataFrame with z, y, x, k (codeword index), dist0, amp0 and pass columns.
    """
    codebook = np.asarray(codebook)
    weights = codebook.sum(axis=1)
    if not np.all(weights == weights[0]):
        raise ValueError("All codewords must have the same Hamming weight")
    T = templates(codebook, off).astype(np.float32)
    U = (T / np.linalg.norm(T, axis=1, keepdims=True)).astype(np.float32)
    on_idx = np.array([np.nonzero(r)[0] for r in codebook], dtype=np.int64)
    K = response_kernel(kernel_sigma, tuple(int(np.ceil(2.7 * s)) for s in kernel_sigma))
    taken = np.zeros(R.shape[1:], bool)
    rows = []
    for p in range(passes):
        cz, cy, cx = _candidates(R, cand_threshold)
        keep = ~taken[cz, cy, cx]
        cz, cy, cx = cz[keep], cy[keep], cx[keep]
        acc, kk, dd, aa = _greedy(R, K, cz, cy, cx, U, T, on_idx, max_dist, min_amplitude, min_magnitude)
        taken[cz[acc], cy[acc], cx[acc]] = True
        rows.append(
            pd.DataFrame(
                {"z": cz[acc], "y": cy[acc], "x": cx[acc], "k": kk[acc], "dist0": dd[acc], "amp0": aa[acc], "pass": p}
            )
        )
    return pd.concat(rows, ignore_index=True)


def pixel_decode(
    R: np.ndarray,
    codebook: np.ndarray,
    min_magnitude: float = 0.5,
    max_dist: float = 0.65,
    min_pixels: int = 2,
    off: np.ndarray | None = None,
) -> pd.DataFrame:
    """Pixel-based decoding: assign each voxel to its nearest unit codeword, then group connected voxels.

    An alternative to :func:`greedy_decode` without a PSF model: each voxel whose normalized response vector has
    norm >= ``min_magnitude`` and lies within ``max_dist`` of a unit codeword is labelled with that codeword, and
    6-connected voxels with the same label form one molecule, placed at its brightest voxel.

    Parameters
    ----------
    R
        A (B, Z, Y, X) array of normalized matched-filter responses.
    codebook
        A (K, B) binary array.
    min_magnitude
        Minimum response vector norm for a voxel to be decoded.
    max_dist
        Maximum distance between the unit response vector and the unit codeword.
    min_pixels
        Minimum number of voxels in a molecule.
    off
        Optional per-bit OFF level relative to the ON level (see :func:`greedy_decode`).

    Returns
    -------
    molecules
        a DataFrame with z, y, x, k, dist0, amp0, pass and n_pix columns.
    """
    import skimage as ski

    codebook = np.asarray(codebook, float)
    T = templates(codebook, off)
    U = (T / np.linalg.norm(T, axis=1, keepdims=True)).astype(np.float32)
    B, Z, Y, X = R.shape
    lab = np.zeros((Z, Y, X), np.int32)
    mag_vol = np.zeros((Z, Y, X), np.float32)
    dist_vol = np.zeros((Z, Y, X), np.float32)
    for z in range(Z):
        v = np.clip(R[:, z].reshape(B, -1), 0, None)
        mag = np.sqrt((v * v).sum(0))
        idx = np.nonzero(mag >= min_magnitude)[0]
        if len(idx) == 0:
            continue
        sims = U @ (v[:, idx] / mag[idx])
        k = sims.argmax(0)
        d = np.sqrt(np.clip(2 - 2 * sims[k, np.arange(len(idx))], 0, None))
        keep = d <= max_dist
        flat = idx[keep]
        lab[z].flat[flat] = k[keep] + 1
        mag_vol[z].flat[flat] = mag[flat]
        dist_vol[z].flat[flat] = d[keep]
    cc = ski.measure.label(lab, background=0, connectivity=1)
    n = cc.max()
    if n == 0:
        return pd.DataFrame(columns=["z", "y", "x", "k", "dist0", "amp0", "pass", "n_pix"])
    flat_cc = cc.ravel()
    sel = np.nonzero(flat_cc)[0]
    ids = flat_cc[sel]
    n_pix = np.bincount(ids, minlength=n + 1)
    dsum = np.bincount(ids, weights=dist_vol.ravel()[sel], minlength=n + 1)
    mags = mag_vol.ravel()[sel]
    order = np.lexsort((-mags, ids))  # brightest voxel first within each component
    first = order[np.r_[True, ids[order][1:] != ids[order][:-1]]]
    peak = sel[first]
    comp = ids[first]
    z, y, x = np.unravel_index(peak, (Z, Y, X))
    out = pd.DataFrame(
        {
            "z": z,
            "y": y,
            "x": x,
            "k": lab.ravel()[peak] - 1,
            "dist0": dsum[comp] / n_pix[comp],
            "amp0": mags[first] / np.sqrt(codebook.sum(1)[0]),
            "pass": 0,
            "n_pix": n_pix[comp],
        }
    )
    return out[out.n_pix >= min_pixels].reset_index(drop=True)


def unmix(
    values: np.ndarray,
    positions: np.ndarray,
    kernel_sigma: tuple = (1.5, 2.7, 2.7),
    cutoff: float = 3.0,
    max_cluster: int = 2000,
):
    """Joint non-negative amplitudes for molecules whose response kernels overlap.

    Parameters
    ----------
    values
        A (N, C) array of matched-filter responses sampled at the molecule positions.
    positions
        A (N, 3) array of molecule positions (z, y, x) in pixels.
    kernel_sigma
        Standard deviation (z, y, x) of the response kernel.
    cutoff
        Molecules closer than this many kernel standard deviations are solved together.
    max_cluster
        Clusters with more molecules than this are not unmixed (their values are kept, overlap is nan). Such
        clusters only arise when molecules are fitted everywhere, e.g. levels set from noise in an empty FOV, and the
        joint solve would need memory quadratic in their size.

    Returns
    -------
    amplitudes
        a (N, C) array of unmixed amplitudes.
    overlap
        a (N,) array: summed kernel overlap with other molecules (0 for an isolated molecule).
    """
    n = len(positions)
    u = np.clip(values, 0, None).astype(float)
    overlap = np.zeros(n)
    if n < 2:
        return u, overlap
    scale = np.asarray(kernel_sigma, float)
    pairs = cKDTree(positions / scale).query_pairs(cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return u, overlap
    adj = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    ncomp, lab = connected_components(adj, directed=False)
    order = np.argsort(lab, kind="stable").astype(np.int64)
    bounds = np.searchsorted(lab[order], np.arange(ncomp + 1)).astype(np.int64)
    sizes = np.diff(bounds)
    big = np.nonzero(sizes > max_cluster)[0]
    if len(big):
        too_big = np.isin(lab, big)
        overlap[too_big] = np.nan
    _nnls_clusters(
        np.ascontiguousarray(positions / scale),
        order,
        bounds,
        np.clip(values, 0, None).astype(float),
        u,
        overlap,
        max_cluster,
    )
    return u, overlap


@nb.njit(cache=True, nogil=True)
def _nnls_clusters(pos, order, bounds, b, u, overlap, max_cluster, iters=200, tol=1e-6):
    """Coordinate-descent NNLS of G u = b for every cluster and channel, G_ij = exp(-|p_i - p_j|^2 / 2)."""
    C = b.shape[1]
    for c in range(len(bounds) - 1):
        m = bounds[c + 1] - bounds[c]
        if m < 2 or m > max_cluster:
            continue
        idx = order[bounds[c] : bounds[c + 1]]
        G = np.empty((m, m))
        for i in range(m):
            for j in range(m):
                d = 0.0
                for a in range(3):
                    t = pos[idx[i], a] - pos[idx[j], a]
                    d += t * t
                G[i, j] = np.exp(-0.5 * d)
            overlap[idx[i]] = G[i].sum() - 1.0
        Q = G.T @ G
        Bc = np.empty((m, C))
        for i in range(m):
            for ch in range(C):
                Bc[i, ch] = b[idx[i], ch]
        # unconstrained solve for all channels at once (G is a Gaussian kernel matrix: symmetric positive definite)
        Gr = G.copy()
        for i in range(m):
            Gr[i, i] += 1e-10
        X = np.linalg.solve(Gr, Bc)
        QB = G.T @ Bc
        for ch in range(C):
            x = np.empty(m)
            neg = False
            for i in range(m):
                x[i] = X[i, ch]
                if x[i] < 0:
                    neg = True
            if neg:  # active constraints: coordinate descent from the clipped solution
                for i in range(m):
                    x[i] = max(x[i], 0.0)
                q = QB[:, ch]
                for _ in range(iters):
                    change = 0.0
                    for i in range(m):
                        g = 0.0
                        for j in range(m):
                            g += Q[i, j] * x[j]
                        g -= q[i]
                        new = max(x[i] - g / Q[i, i], 0.0)
                        change = max(change, abs(new - x[i]))
                        x[i] = new
                    if change < tol * (1.0 + np.abs(x).max()):
                        break
            for i in range(m):
                u[idx[i], ch] = x[i]


def templates(codebook: np.ndarray, off: np.ndarray | None = None) -> np.ndarray:
    """Expected normalized response of each codeword: 1 in ON bits and ``off[b]`` in OFF bits (K x B)."""
    codebook = (np.asarray(codebook) > 0).astype(float)
    if off is None:
        return codebook
    off = np.asarray(off, float)
    if off.shape != (codebook.shape[1],):
        raise ValueError("off must have one value per codebook bit")
    return codebook + (1 - codebook) * np.clip(off, 0, None)[None, :]


def nearest_codeword(amplitudes: np.ndarray, codebook: np.ndarray, off: np.ndarray | None = None):
    """Codeword index, unit-vector distance, mean ON amplitude and max relative OFF amplitude for each row.

    ``off`` is an optional per-bit OFF level (see :func:`greedy_decode`); the returned OFF amplitude is in excess of it.
    """
    codebook = np.asarray(codebook)
    T = templates(codebook, off)
    U = T / np.linalg.norm(T, axis=1, keepdims=True)
    mag = np.linalg.norm(amplitudes, axis=1) + 1e-12
    sims = (amplitudes / mag[:, None]) @ U.T
    k = sims.argmax(1)
    dist = np.sqrt(np.clip(2 - 2 * sims[np.arange(len(k)), k], 0, None))
    on = codebook[k] > 0
    amp = (amplitudes * on).sum(1) / on.sum(1)
    excess = amplitudes - T[k] * amp[:, None] if off is not None else amplitudes
    off = np.where(on, -np.inf, excess).max(1) / np.maximum(amp, 1e-12)
    return k, dist, amp, mag, off


def codeword_margin(amplitudes: np.ndarray, codebook: np.ndarray, off: np.ndarray | None = None) -> np.ndarray:
    """Distance to the second-nearest codeword minus distance to the nearest one, for each row.

    A molecule that sits between two codewords (small margin) is more likely to be misread than one whose vector
    points clearly at a single codeword. Used as a feature for target-decoy scoring.
    """
    T = templates(codebook, off)
    U = T / np.linalg.norm(T, axis=1, keepdims=True)
    mag = np.linalg.norm(amplitudes, axis=1) + 1e-12
    sims = (amplitudes / mag[:, None]) @ U.T
    if sims.shape[1] < 2:
        return np.full(len(sims), np.nan)
    top = -np.partition(-sims, 1, axis=1)[:, :2]
    d = np.sqrt(np.clip(2 - 2 * top, 0, None))
    return d[:, 1] - d[:, 0]


def merge_duplicates(molecules: pd.DataFrame, radius: tuple = (2, 1, 1)) -> pd.DataFrame:
    """Merge molecules of the same codeword closer than ``radius`` (z, y, x) pixels in every axis.

    When the response kernel is a little too narrow, peel-off leaves the tail of a molecule, which is then fitted as a
    second copy of the same codeword one or two z-slices away. Each group of same-codeword molecules within ``radius``
    (Chebyshev distance, linked transitively) keeps only its brightest member (largest ``amp0``).

    Parameters
    ----------
    molecules
        A DataFrame with z, y, x, k and amp0 columns.
    radius
        Maximum separation (z, y, x) in pixels for two molecules to be merged. A radius of 0 in any axis disables
        merging.

    Returns
    -------
    molecules
        the molecules that are kept, in their original order, with a ``merged`` column: the number of molecules
        merged into each.
    """
    out = molecules.reset_index(drop=True).copy()
    out["merged"] = 0
    if len(out) < 2 or min(radius) <= 0:
        return out
    pos = out[["z", "y", "x"]].values.astype(float) / np.asarray(radius, float)
    # separate codewords by a large offset so one tree serves all of them
    pos[:, 0] += out.k.values.astype(float) * (pos[:, 0].max() - pos[:, 0].min() + 10)
    pairs = cKDTree(pos).query_pairs(1.0 + 1e-9, p=np.inf, output_type="ndarray")
    if len(pairs) == 0:
        return out
    n = len(out)
    adj = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(adj, directed=False)
    order = np.lexsort((-out.amp0.values, lab))
    first = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
    sizes = np.bincount(lab)
    keep = np.zeros(n, bool)
    keep[first] = True
    out.loc[first, "merged"] = sizes[lab[first]] - 1
    return out[keep].reset_index(drop=True)


def decoy_weights(
    dist: np.ndarray,
    amp: np.ndarray,
    is_decoy: np.ndarray,
    n_targets: int,
    n_decoys: int,
    dist_bins: tuple = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 2.0),
    amp_bins: int = 5,
) -> np.ndarray:
    """Probability that each molecule is a real target molecule, from the decoys around it.

    Debris and noise match decoy codewords about as often (per codeword) as target codewords, real molecules only
    match targets. Molecules are binned by distance and amplitude (quantile bins); in each bin the local false
    fraction among target calls is ``decoys x n_targets / n_decoys / targets``. Target molecules get weight
    ``1 - local false fraction`` (clipped to [0, 1]), decoys get 0. Without decoys every target gets 1.

    Parameters
    ----------
    dist
        Distance of each molecule to its codeword.
    amp
        Amplitude of each molecule.
    is_decoy
        Whether each molecule was called as a decoy codeword.
    n_targets
        Number of target codewords decoded.
    n_decoys
        Number of decoy codewords decoded.
    dist_bins
        Distance bin edges.
    amp_bins
        Number of amplitude quantile bins.

    Returns
    -------
    weights
        a float array with one weight per molecule.
    """
    is_decoy = np.asarray(is_decoy, bool)
    w = (~is_decoy).astype(float)
    if n_decoys == 0 or is_decoy.sum() == 0 or len(dist) == 0:
        return w
    la = np.log(np.clip(np.asarray(amp, float), 1e-6, None))
    edges = np.unique(np.quantile(la, np.linspace(0, 1, amp_bins + 1)[1:-1]))
    bd = np.clip(np.digitize(dist, dist_bins[1:-1]), 0, len(dist_bins) - 2)
    ba = np.digitize(la, edges)
    cell = bd * (len(edges) + 1) + ba
    n_cell = (len(dist_bins) - 1) * (len(edges) + 1)
    t = np.bincount(cell[~is_decoy], minlength=n_cell).astype(float)
    d = np.bincount(cell[is_decoy], minlength=n_cell).astype(float)
    lfdr = np.clip(d * n_targets / n_decoys / np.maximum(t, 1), 0, 1)
    return np.where(is_decoy, 0.0, 1 - lfdr[cell])


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` with non-negative ``weights`` (nan if all weights are zero)."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    keep = weights > 0
    if not keep.any():
        return np.nan
    v, w = values[keep], weights[keep]
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cw, 0.5 * cw[-1])])


def _gauss_fit(offsets: np.ndarray, profile: np.ndarray, background: bool = True) -> float:
    """Standard deviation of a Gaussian fitted to a peak-normalized 1D profile, with a constant background or not."""
    from scipy.optimize import curve_fit

    try:
        if background:
            p, _ = curve_fit(
                lambda x, a, s, c: a * np.exp(-0.5 * (x / s) ** 2) + c,
                offsets,
                profile,
                p0=(profile.max() - profile.min(), 1.5, profile.min()),
                maxfev=5000,
            )
            return float(abs(p[1]))
        p, _ = curve_fit(lambda x, s: np.exp(-0.5 * (x / s) ** 2), offsets, profile, p0=(1.5,), maxfev=5000)
        return float(abs(p[0]))
    except RuntimeError:
        return np.nan


def measure_kernel(
    hp: list,
    molecules: pd.DataFrame,
    codebook: np.ndarray,
    filter_sigma: tuple = (0.7, 1.5, 1.5),
    radius: tuple = (4, 7, 7),
    max_molecules: int = 2000,
    background: bool = True,
) -> tuple:
    """Measure the response kernel (z, y, x standard deviations of one molecule after matched filtering).

    For bright, confident, isolated molecules the matched-filter response of every ON bit is sampled along z, y and
    x through the molecule, normalized to the peak, and averaged. A Gaussian plus a constant is fitted to each axis:
    the constant absorbs local background and undetected neighbours, which in dense tissue would otherwise widen the
    kernel (a kernel that is too wide mixes neighbours' lineage-mark signal when unmixing).

    Parameters
    ----------
    hp
        The high-passed (Z, Y, X) images of the codebook bits, in codebook bit order (each normalized or not: the
        profiles are normalized per molecule).
    molecules
        Molecules to measure, with z, y, x and k columns. Pick bright, confident, isolated ones.
    codebook
        A (K, B) binary array.
    filter_sigma
        Matched filter sigma (z, y, x).
    radius
        Profile half-length (z, y, x) in pixels.
    max_molecules
        Use at most this many molecules (the brightest if an ``amp0`` column is given).
    background
        Fit a constant background with the Gaussian. Without it, everything around the peak counts as the molecule's
        tail and the kernel comes out wider.

    Returns
    -------
    sigma
        a (z, y, x) tuple of floats (nan where the fit failed), and the number of molecules used.
    """
    m = molecules
    if "amp0" in m.columns:
        m = m.sort_values("amp0", ascending=False)
    m = m.head(max_molecules)
    if len(m) == 0:
        return (np.nan, np.nan, np.nan), 0
    codebook = np.asarray(codebook) > 0
    z, y, x, k = (m[c].values.astype(np.int64) for c in ("z", "y", "x", "k"))
    shape = hp[0].shape
    sigma = []
    for axis, r in enumerate(radius):
        offs = np.arange(-r, r + 1)
        prof = np.zeros((len(m), len(offs)))
        cnt = np.zeros(len(m))
        for b in range(codebook.shape[1]):
            sel = np.nonzero(codebook[k, b])[0]
            if len(sel) == 0:
                continue
            cols = []
            for o in offs:
                c = [z[sel].copy(), y[sel].copy(), x[sel].copy()]
                c[axis] = np.clip(c[axis] + o, 0, shape[axis] - 1)
                cols.append(sample_matched(hp[b], *c, filter_sigma))
            v = np.stack(cols, axis=1)
            peak = v[:, r : r + 1]
            ok = peak[:, 0] > 0
            prof[sel[ok]] += v[ok] / peak[ok]
            cnt[sel[ok]] += 1
        ok = cnt > 0
        # molecules near the volume edge would have clipped (flat) profiles
        pos = (z, y, x)[axis]
        ok &= (pos - r >= 0) & (pos + r < shape[axis])
        if ok.sum() < 10:
            sigma.append(np.nan)
            continue
        sigma.append(_gauss_fit(offs.astype(float), np.median(prof[ok] / cnt[ok, None], axis=0), background))
    return tuple(sigma), len(m)


def background_noise(R: np.ndarray) -> tuple:
    """Robust background level and spread of each bit of a (B, Z, Y, X) response (median, 84th - 50th percentile)."""
    sub = R[:, :, ::2, ::2].reshape(R.shape[0], -1)
    p50, p84 = np.percentile(sub, [50, 84], axis=1)
    return p50, np.maximum(p84 - p50, 1e-6)


def fit_illumination(
    y: np.ndarray,
    x: np.ndarray,
    values: np.ndarray,
    shape: tuple,
    degree: int = 3,
    grid: int = 24,
    min_count: int = 20,
    floor: float = 0.3,
) -> np.ndarray:
    """Smooth gain map (max 1) from relative molecule brightness at each position.

    The median of ``values`` in each cell of a ``grid`` x ``grid`` lattice gives the relative brightness there. A 2D
    polynomial of ``degree``, fitted to the cell medians weighted by sqrt(count), is evaluated over the image,
    normalized to a maximum of 1 and clipped at ``floor`` (corners are poorly sampled).

    Parameters
    ----------
    y, x
        Molecule positions in pixels.
    values
        Relative brightness of each molecule (e.g. ON-bit amplitude / the FOV's ON level).
    shape
        (Y, X) image shape.
    degree
        Polynomial degree.
    grid
        Number of grid cells per axis.
    min_count
        Minimum molecules per grid cell.
    floor
        Minimum gain.

    Returns
    -------
    gain
        a (Y, X) float32 array.
    """
    Y, X = shape
    gy = np.clip((np.asarray(y) * grid // Y).astype(int), 0, grid - 1)
    gx = np.clip((np.asarray(x) * grid // X).astype(int), 0, grid - 1)
    df = pd.DataFrame({"g": gy * grid + gx, "v": values})
    agg = df.groupby("g").v.agg(["median", "size"])
    agg = agg[agg["size"] >= min_count]
    if len(agg) < (degree + 1) * (degree + 2) // 2 * 2:
        return np.ones(shape, np.float32)
    cy = (agg.index.values // grid + 0.5) * Y / grid
    cx = (agg.index.values % grid + 0.5) * X / grid

    def design(yy, xx):
        yy, xx = 2 * yy / (Y - 1) - 1, 2 * xx / (X - 1) - 1
        return np.stack([yy**i * xx**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1)

    w = np.sqrt(agg["size"].values)
    coef, *_ = np.linalg.lstsq(design(cy, cx) * w[:, None], agg["median"].values * w, rcond=None)
    step = 16
    yy, xx = np.mgrid[0:Y:step, 0:X:step].astype(float)
    small = design(yy + step / 2 - 0.5, xx + step / 2 - 0.5) @ coef
    full = np.kron(small, np.ones((step, step)))[:Y, :X]
    full = full / full.max()
    return np.clip(full, floor, 1).astype(np.float32)
