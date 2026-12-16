r"""Konno-Ohmachi spectral smoothing.

The smoothing window centred on frequency $f_c$ is

$W(f; f_c) = \left[\frac{\sin(b \log_{10}(f / f_c))}{b \log_{10}(f / f_c)}\right]^4$

where $b$ is the bandwidth, with the removable singularity $W(f_c; f_c) = 1$
and the limit $W(0; f_c) = 0$.
"""

import functools

import numpy as np
import numpy.typing as npt

DEFAULT_BANDWIDTH = 188.5
"""Bandwidth of the Konno-Ohmachi window. Lower values smooth more strongly.
Default matches Section 3.6.3 of NGA-West3 report."""

MATRIX_CACHE_SIZE = 8
"""How many matrices `interpolated_smoothing_matrix` keeps for reuse."""

MATRIX_BLOCK_BYTES = 2**20
"""Working-set target when building a matrix (bytes). Blocks that stay in
cache build several times faster than whole-matrix temporaries."""


def _check_bandwidth(bandwidth: float) -> None:
    """Reject a Konno-Ohmachi bandwidth that is not positive and finite.

    Parameters
    ----------
    bandwidth : float
        Bandwidth of the Konno-Ohmachi window.

    Raises
    ------
    ValueError
        If `bandwidth` is zero, negative, infinite or NaN.
    """
    if not (np.isfinite(bandwidth) and bandwidth > 0):
        raise ValueError(f"bandwidth must be positive and finite, got {bandwidth}")


def interpolated_smoothing_matrix(
    n_bins: int,
    positions: npt.ArrayLike,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> npt.NDArray[np.float64]:
    """Build the matrix that smooths a spectrum and interpolates it in one step.

    Smoothing onto every real-FFT bin and then linearly interpolating onto a few
    output frequencies are both linear, so they compose into a single
    `(n_positions, n_bins)` matrix, applied with `spectra @ matrix.T`. That
    costs `n_positions * n_bins` per spectrum, where smoothing every bin first
    costs `n_bins**2`, and gives the same values.

    Row `r` holds the weights behind output position `r`. At a whole position
    `c` that is the window centred on bin `c`, normalised to sum to one, so
    `positions = np.arange(n_bins)` gives the full smoothing matrix.

    Parameters
    ----------
    n_bins : int
        Number of real-FFT bins the matrix smooths over.
    positions : array_like
        Where to evaluate the smoothed spectrum, in fractional bins: an output
        frequency `f` sits at `f / bin_spacing`.
    bandwidth : float, optional
        Bandwidth of the Konno-Ohmachi window.

    Returns
    -------
    ndarray of float64
        An `(n_positions, n_bins)` row-major matrix whose rows each sum to one.
        It is cached and shared between callers, so it is read-only.

    Raises
    ------
    ValueError
        If `bandwidth` is not positive and finite, or a position is outside
        `[0, n_bins - 1]`.
    """
    _check_bandwidth(bandwidth)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    if positions.ndim != 1:
        raise ValueError(f"positions must be one dimensional, got {positions.ndim=}")
    if not np.all((positions >= 0) & (positions <= n_bins - 1)):
        raise ValueError(f"positions must lie in [0, {n_bins - 1}]")
    return _interpolated_rows(n_bins, float(bandwidth), positions.tobytes())


@functools.lru_cache(maxsize=MATRIX_CACHE_SIZE)
def _interpolated_rows(
    n_bins: int, bandwidth: float, position_bytes: bytes
) -> npt.NDArray[np.float64]:
    """Cached builder behind `interpolated_smoothing_matrix`.

    Building the matrix costs far more than applying it, and records that share
    a padded length, timestep and output frequencies share a matrix.

    Parameters
    ----------
    n_bins : int
        Number of real-FFT bins the matrix smooths over.
    bandwidth : float
        Bandwidth of the Konno-Ohmachi window.
    position_bytes : bytes
        The float64 positions, as bytes so that they can key the cache.

    Returns
    -------
    ndarray of float64
        The `(n_positions, n_bins)` matrix, read-only because it is shared
        between callers.
    """
    positions = np.frombuffer(position_bytes, dtype=np.float64)
    lower = np.floor(positions).astype(np.intp)
    upper = np.minimum(lower + 1, n_bins - 1)
    upper_weight = positions - lower

    # The window needs sin(x) for x = scaled[bin] - scaled[centre]. Taking it
    # from the angle-difference identity costs two products per element where
    # calling sin would cost a transcendental. Bin zero has no logarithm; its
    # column is overwritten below, so any finite stand-in will do.
    scaled = bandwidth * np.log10(np.maximum(np.arange(n_bins), 1))
    sin, cos = np.sin(scaled), np.cos(scaled)

    matrix = np.empty((len(positions), n_bins), dtype=np.float64)
    # Two float64 arrays of a block's windows are live at once.
    step = max(1, MATRIX_BLOCK_BYTES // (2 * n_bins * matrix.itemsize))
    for start in range(0, len(positions), step):
        rows = slice(start, start + step)
        # Neighbouring positions share the bins that bracket them, so each
        # distinct centre's window is built once.
        centres, index = np.unique(
            np.concatenate([lower[rows], upper[rows]]), return_inverse=True
        )
        centre = centres[:, np.newaxis]
        windows = sin * cos[centre]
        windows -= cos * sin[centre]
        with np.errstate(invalid="ignore"):
            # 0/0 at the centre, replaced by the limit below.
            windows /= scaled - scaled[centre]
        windows *= windows
        windows *= windows
        windows[np.arange(len(centres)), centres] = 1.0
        windows[:, 0] = 0.0
        if centres[0] == 0:
            # Nothing is within any bandwidth of 0 Hz but 0 Hz itself.
            windows[0] = 0.0
            windows[0, 0] = 1.0
        windows /= windows.sum(axis=1, keepdims=True)

        index_lower, index_upper = np.split(index, 2)
        weight = upper_weight[rows, np.newaxis]
        np.multiply(windows[index_lower], 1 - weight, out=matrix[rows])
        matrix[rows] += windows[index_upper] * weight
    matrix.setflags(write=False)
    return matrix


def clear_matrix_cache() -> None:
    """Drop every matrix `interpolated_smoothing_matrix` has cached."""
    _interpolated_rows.cache_clear()
