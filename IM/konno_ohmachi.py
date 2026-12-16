"""Konno-Ohmachi spectral smoothing."""

import functools

import numpy as np
import numpy.typing as npt

from IM import _core

DEFAULT_BANDWIDTH = 188.5
"""Bandwidth of the Konno-Ohmachi window. Lower values smooth more strongly.
Default matches Section 3.6.3 of NGA-West3 report."""

MATRIX_CACHE_SIZE = 8
"""How many matrices `interpolated_smoothing_matrix` keeps for reuse."""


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
    n_bins: int, bandwidth: float, positions: bytes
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
    positions : bytes
        The float64 positions, as bytes so that they can key the cache.

    Returns
    -------
    ndarray of float64
        The `(n_positions, n_bins)` matrix, read-only because it is shared
        between callers.
    """
    matrix = _core._konno_ohmachi_interpolated_rows(
        n_bins, bandwidth, np.frombuffer(positions, dtype=np.float64)
    )
    matrix.setflags(write=False)
    return matrix


def clear_matrix_cache() -> None:
    """Drop every matrix `interpolated_smoothing_matrix` has cached."""
    _interpolated_rows.cache_clear()
