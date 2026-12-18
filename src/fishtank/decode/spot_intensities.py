from collections.abc import Callable

import numpy as np


def _circle_mask(x, y, radius, shape):
    """Create a circular mask."""
    y, x = np.ogrid[-y : shape[0] - y, -x : shape[1] - x]
    mask = x**2 + y**2 <= radius**2
    return mask


def _spot_intensity(img, x, y, z, radius, mask, agg=np.max, z_radius=0):
    """Get intensity vector for a spot."""
    y_min, y_max = max(0, y - radius), min(img.shape[-2], y + radius + 1)
    x_min, x_max = max(0, x - radius), min(img.shape[-1], x + radius + 1)
    if y_max - y_min != mask.shape[-2] or x_max - x_min != mask.shape[-1]:
        if y > img.shape[-2] or y < 0 or x > img.shape[-1] or x < 0:
            return np.ones(img.shape[0]) * np.nan
        mask = _circle_mask(x - x_min, y - y_min, radius, (y_max - y_min, x_max - x_min))
    if z is None:
        intensity = agg(img[:, y_min:y_max, x_min:x_max][:, mask], axis=-1)
    else:
        if z >= img.shape[-3] or z < 0:
            return np.ones(img.shape[0]) * np.nan
        z_min, z_max = max(0, z - z_radius), min(img.shape[-3], z + z_radius + 1)
        intensity = agg(img[:, z_min:z_max, y_min:y_max, x_min:x_max][:, :, mask].reshape(img.shape[0], -1), axis=-1)
    return intensity


def spot_intensities(
    img: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray | None = None,
    radius: int = 5,
    agg: Callable = np.max,
    z_radius: int = 0,
) -> np.ndarray:
    """Get spot intensities.

    Parameters
    ----------
    img
        A (Y,X), (C,Y,X) or (C,Z,Y,X) image.
    x
        A numpy array of x coordinates.
    y
        A numpy array of y coordinates.
    z
        A numpy array of z coordinates. If None, the image is assumed to be 2D.
    radius
        The radius of the spot in pixels.
    agg
        The aggregation function to use.
    z_radius
        Number of z-slices above and below each spot's z to include in the aggregation.
        0 (default) uses only the spot's z-slice. Ignored for 2D images.

    Returns
    -------
    intensities
        a N x C numpy array of intensities where N is the number of spots and C is the number of channels.
    """
    # Setup
    if z is None:
        if img.ndim == 4:
            raise ValueError("z must be specified for images with 4 dimensions")
        if img.ndim == 2:
            img = img[np.newaxis, ...]
    else:
        if img.ndim == 2:
            raise ValueError("z must be None for images with 2 dimensions")
        elif img.ndim == 3:
            img = img[np.newaxis, ...]
    intensities = np.zeros((len(x), img.shape[0]))
    circle_mask = _circle_mask(radius, radius, radius, (2 * radius + 1, 2 * radius + 1))
    # Get intensities
    for i in range(len(x)):
        if z is None:
            intensities[i] = _spot_intensity(img, x[i], y[i], None, radius, circle_mask, agg)
        else:
            intensities[i] = _spot_intensity(img, x[i], y[i], z[i], radius, circle_mask, agg, z_radius)
    return intensities
