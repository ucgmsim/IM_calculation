"""Intensity Measure Implementations."""

import functools
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from enum import IntEnum, StrEnum

import numpy as np
import numpy.typing as npt
import scipy as sp
import xarray as xr

from IM import (
    _core,
    konno_ohmachi,
)

ChunkedWaveformArray = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]

Waveform = xr.DataArray | np.ndarray

WAVEFORM_DIMS = ("component", "station", "time")
ROTD_COMPONENTS = (
    "000",
    "090",
    "ver",
    "geom",
    "rotd0",
    "rotd50",
    "rotd100",
    "rotd0_orientation",
    "rotd100_orientation",
)
GEOM_COMPONENTS = ("000", "090", "ver", "geom")
FAS_COMPONENTS = (*ROTD_COMPONENTS, "eas")

ROTD_ANGLES = np.radians(np.arange(180.0))
"""Rotation angles RotD is sampled at: 0, 1, ..., 179 degrees."""
ROTD_BLOCK_BYTES = 64 * 2**20
"""Working-set target for the rotated spectra of one station (bytes)."""
_BLAS_CALLERS = threading.BoundedSemaphore(64)
"""Held while a kernel calls BLAS, to bound how many threads do so at once.

numpy's bundled OpenBLAS has 128 buffer slots, and corrupts memory if it runs
out. Its own threads, up to 64, each keep one, which leaves 64 for the threads
calling it.
"""

DAMPING = 0.05
G = 981


class Component(IntEnum):
    """Component index enumeration."""

    COMP_0 = 0
    """Index for the 0° component of a waveform."""
    COMP_90 = 1
    """Index for the 90° component of a waveform."""
    COMP_VER = 2
    """Index for the vertical component of a waveform."""


class IM(StrEnum):
    """Intensity Measure enumeration."""

    PGA = "PGA"
    PGV = "PGV"
    PGD = "PGD"
    CAV = "CAV"
    CAV5 = "CAV5"
    Ds575 = "Ds575"
    Ds595 = "Ds595"
    AI = "AI"
    pSA = "pSA"  # noqa: N815
    FAS = "FAS"
    MMI = "MMI"


def _as_waveform(waveform: Waveform) -> xr.DataArray:
    """Normalise a waveform into a DataArray with `component` and `time` dims.

    Parameters
    ----------
    waveform : Waveform
        Either a bare `(n_components, n_stations, nt)` ndarray, or an
        `xr.DataArray` with `component` and `time` dimensions.

    Returns
    -------
    xr.DataArray
        The waveform as a DataArray suitable to pass to `xr.apply_ufunc`.

    Raises
    ------
    TypeError
        If the waveform has the wrong number of dimensions, is missing the
        `component`/`time` dimensions, or does not have 3 components.
    ValueError
        If the waveform has fewer than 2 timesteps.
    """
    if not isinstance(waveform, xr.DataArray):
        array = np.asarray(waveform)
        if array.ndim != 3:
            raise TypeError(
                "Waveform must have shape (n_components, n_stations, nt), "
                f"but {array.shape=}"
            )
        waveform = xr.DataArray(array, dims=WAVEFORM_DIMS)

    missing = {"component", "time"}.difference(waveform.dims)
    if missing:
        raise TypeError(f"Waveform is missing dimensions {sorted(missing)}")
    if waveform.sizes["component"] != len(Component):
        raise TypeError(
            f"Waveform must have {len(Component)} components, "
            f"but {waveform.sizes['component']=}"
        )
    if waveform.sizes["time"] < 2:
        raise ValueError(
            f"Waveform must have at least 2 timesteps, but {waveform.sizes['time']=}"
        )
    if waveform.chunks is not None:
        waveform = waveform.chunk({"component": -1, "time": -1})
    return waveform


def _components(block: np.ndarray) -> tuple[ChunkedWaveformArray, tuple[int, ...]]:
    """Split an `apply_ufunc` block into contiguous per-component matrices.

    Parameters
    ----------
    block : ndarray
        A block as received by an `apply_ufunc` kernel, of shape
        `(*lead, n_components, nt)`.

    Returns
    -------
    ChunkedWaveformArray
        The per-component matrices, contiguous float64, shape
        `(n_components, prod(lead), nt)`.
    tuple of int
        The original leading shape, to reshape kernel output back into.
    """
    n_components, nt = block.shape[-2:]
    lead = block.shape[:-2]
    components = np.ascontiguousarray(np.moveaxis(block, -2, 0), dtype=np.float64)
    return components.reshape(n_components, -1, nt), lead


def _im_dataset(
    kernel: Callable[..., np.ndarray],
    waveform: Waveform,
    components: Sequence[str],
    *,
    name: str,
    extra_dims: Mapping[str, npt.NDArray] | None = None,
    kwargs: Mapping[str, object] | None = None,
) -> xr.Dataset:
    """Run a per-station kernel over a waveform, one data variable per component.

    Parameters
    ----------
    kernel : callable
        Function to apply to each waveform block.
    waveform : Waveform
        The waveform to compute the IM for.
    components : sequence of str
        Names of the components the kernel produces, in output order.
    name : str
        Name recorded in `dataset.attrs["name"]`, identifying the IM. This is
        the only place the IM name is carried, since `components` become
        data variables rather than a `component` dimension.
    extra_dims : mapping of str to ndarray, optional
        Extra output dimensions the kernel introduces (e.g. `period` for pSA,
        `frequency` for FAS), mapping dimension name to coordinate values.
    kwargs : mapping, optional
        Extra keyword arguments passed through to `kernel`.

    Returns
    -------
    xr.Dataset
        One data variable per component, sharing the input's `station`
        dimension and any non-dimension coordinates (e.g. real station
        names, `latitude`, `longitude`).
    """
    extra_dims = extra_dims or {}
    kwargs = kwargs or {}
    waveform = _as_waveform(waveform)

    result = xr.apply_ufunc(
        kernel,
        waveform,
        input_core_dims=[["component", "time"]],
        output_core_dims=[[*extra_dims, "im_component"]],
        kwargs=dict(kwargs),
        keep_attrs=False,
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={
            "output_sizes": {"im_component": len(components)}
            | {dim: len(values) for dim, values in extra_dims.items()}
        },
    )
    result = result.assign_coords(im_component=list(components), **extra_dims)
    dataset = result.to_dataset("im_component")
    dataset.attrs = {"name": name}
    return dataset


def _rotd_kernel(
    block: np.ndarray,
    *,
    transform: Callable[[ChunkedWaveformArray], ChunkedWaveformArray] | None = None,
) -> np.ndarray:
    """Kernel for `compute_intensity_measure_rotd`.

    Parameters
    ----------
    block : ndarray
        A `(*lead, n_components, nt)` waveform block.
    transform : callable, optional
        Applied to the `(3, n_rows, nt)` component matrices before taking
        peaks (e.g. integration for PGV/PGD). Must preserve the leading
        `(3, n_rows, ...)` shape.

    Returns
    -------
    ndarray
        A `(*lead, len(ROTD_COMPONENTS))` array.
    """
    components, lead = _components(block)
    if transform is not None:
        components = transform(components)
    comp_0, comp_90, comp_ver = components
    peak_0 = np.abs(comp_0).max(axis=-1)
    peak_90 = np.abs(comp_90).max(axis=-1)
    peak_ver = np.abs(comp_ver).max(axis=-1)
    # (rows, 5) = rotd0, rotd50, rotd100 then the RotD0 and RotD100 orientations.
    stats = _core._rotd(comp_0, comp_90)
    peaks = np.stack([peak_0, peak_90, peak_ver, np.sqrt(peak_0 * peak_90)], axis=-1)
    out = np.concatenate([peaks, stats], axis=-1)
    return out.reshape(lead + (len(ROTD_COMPONENTS),))


def compute_intensity_measure_rotd(
    waveforms: Waveform,
    name: str,
    *,
    transform: Callable[[ChunkedWaveformArray], ChunkedWaveformArray] | None = None,
) -> xr.Dataset:
    """Generic wrapper to compute peak values and RotD statistics for IMs.

    Parameters
    ----------
    waveforms : Waveform
        Waveform data with shape (n_components, n_stations, nt).
    name : str
        Name of the resulting dataset (recorded in `dataset.attrs["name"]`).
    transform : callable, optional
        Applied to the acceleration components before taking peaks (e.g.
        integration to velocity/displacement for PGV/PGD).

    Returns
    -------
    xr.Dataset
        One data variable per component in `ROTD_COMPONENTS`: peak values for
        `['000', '090', 'ver', 'geom', 'rotd0', 'rotd50', 'rotd100']`, then
        `rotd0_orientation` and `rotd100_orientation` holding the angle
        (degrees) at which RotD0 and RotD100 occur.
    """
    return _im_dataset(
        functools.partial(_rotd_kernel, transform=transform),
        waveforms,
        ROTD_COMPONENTS,
        name=name,
    )


def _velocity(components: ChunkedWaveformArray, dt: float) -> ChunkedWaveformArray:
    """Integrate acceleration (g) to velocity (cm/s).

    Parameters
    ----------
    components : ChunkedWaveformArray
        Per-component acceleration matrices, shape `(3, n_rows, nt)`.
    dt : float
        Timestep resolution (s).

    Returns
    -------
    ChunkedWaveformArray
        Velocity matrices (cm/s), shape `(3, n_rows, nt - 1)`.
    """
    return G * sp.integrate.cumulative_trapezoid(components, dx=dt, axis=-1)


def _displacement(components: ChunkedWaveformArray, dt: float) -> ChunkedWaveformArray:
    """Integrate acceleration (g) to displacement (cm).

    Parameters
    ----------
    components : ChunkedWaveformArray
        Per-component acceleration matrices, shape `(3, n_rows, nt)`.
    dt : float
        Timestep resolution (s).

    Returns
    -------
    ChunkedWaveformArray
        Displacement matrices (cm), shape `(3, n_rows, nt)`.
    """
    velocity = sp.integrate.cumulative_trapezoid(components, dx=dt, axis=-1, initial=0)
    # In-place multiplication to avoid yet another allocation
    np.multiply(G, velocity, out=velocity)
    return sp.integrate.cumulative_trapezoid(velocity, dx=dt, axis=-1, initial=0)


def peak_ground_acceleration(waveform: Waveform) -> xr.Dataset:
    """Compute Peak Ground Acceleration (PGA) in g.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms with shape (n_components, n_stations, nt).

    Returns
    -------
    xr.Dataset
        One data variable per component containing PGA values (g) for
        standard and rotated components.
    """
    return compute_intensity_measure_rotd(waveform, IM.PGA.value)


def peak_ground_velocity(waveform: Waveform, dt: float) -> xr.Dataset:
    """Compute Peak Ground Velocity (PGV) in cm/s via trapezoidal integration.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    dt : float
        Timestep resolution (s).

    Returns
    -------
    xr.Dataset
        One data variable per component containing PGV values (cm/s) for
        standard and rotated components.
    """
    return compute_intensity_measure_rotd(
        waveform, IM.PGV.value, transform=functools.partial(_velocity, dt=dt)
    )


def peak_ground_displacement(waveform: Waveform, dt: float) -> xr.Dataset:
    """Compute Peak Ground Displacement (PGD) for waveforms.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms in g units.
    dt : float
        Timestep resolution of the waveform array.

    Returns
    -------
    xr.Dataset
        One data variable per component containing PGD values (cm) with
        rotated components.
    """
    return compute_intensity_measure_rotd(
        waveform, IM.PGD.value, transform=functools.partial(_displacement, dt=dt)
    )


def _cav_kernel(block: np.ndarray, *, dt: float, threshold: float | None) -> np.ndarray:
    """Kernel for `cumulative_absolute_velocity`.

    Parameters
    ----------
    block : ndarray
        A `(*lead, n_components, nt)` acceleration block (g).
    dt : float
        Timestep resolution (s).
    threshold : float or None
        Acceleration threshold ($cm/s^2$). Samples below it are zeroed
        before integrating. `None` or zero integrates the record as-is.

    Returns
    -------
    ndarray
        A `(*lead, len(GEOM_COMPONENTS))` array of CAV values (m/s).
    """
    components, lead = _components(block)
    if threshold:
        components = np.where(np.abs(components) < threshold / G, 0.0, components)
    comp_0, comp_90, comp_ver = components
    cav_0 = _core._cav(comp_0, dt)
    cav_90 = _core._cav(comp_90, dt)
    cav_ver = _core._cav(comp_ver, dt)
    out = np.stack([cav_0, cav_90, cav_ver, np.sqrt(cav_0 * cav_90)], axis=-1)
    return out.reshape(lead + (len(GEOM_COMPONENTS),))


def cumulative_absolute_velocity(
    waveform: Waveform,
    dt: float,
    threshold: float | None = None,
) -> xr.Dataset:
    """Compute Cumulative Absolute Velocity (CAV) in m/s.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    dt : float
        Timestep resolution (s).
    threshold : float, optional
        Acceleration threshold ($cm/s^2$). Values below this are ignored (e.g. 5 for CAV5).

    Returns
    -------
    xr.Dataset
        One data variable per component (`attrs["name"]` is `CAV5` if
        `threshold` is 5, `CAV` if unset, else `CAV{threshold}`) containing
        CAV values (m/s) for ['000', '090', 'ver', 'geom'].
    """
    if not threshold:
        name = IM.CAV.value
    elif threshold == 5:
        name = IM.CAV5.value
    else:
        name = f"CAV{threshold:g}"
    return _im_dataset(
        _cav_kernel,
        waveform,
        GEOM_COMPONENTS,
        name=name,
        kwargs={"dt": dt, "threshold": threshold},
    )


def _arias_kernel(block: np.ndarray, *, dt: float) -> np.ndarray:
    """Kernel for `arias_intensity`.

    Parameters
    ----------
    block : ndarray
        A `(*lead, n_components, nt)` acceleration block (g).
    dt : float
        Timestep resolution (s).

    Returns
    -------
    ndarray
        A `(*lead, len(GEOM_COMPONENTS))` array of Arias intensities (m/s).
    """
    components, lead = _components(block)
    comp_0, comp_90, comp_ver = components
    ai_0 = _core._arias_intensity(comp_0, dt)
    ai_90 = _core._arias_intensity(comp_90, dt)
    ai_ver = _core._arias_intensity(comp_ver, dt)
    out = np.stack([ai_0, ai_90, ai_ver, np.sqrt(ai_0 * ai_90)], axis=-1)
    return out.reshape(lead + (len(GEOM_COMPONENTS),))


def arias_intensity(waveform: Waveform, dt: float) -> xr.Dataset:
    """Compute Arias Intensity (AI) in m/s.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    dt : float
        Timestep resolution (s).

    Returns
    -------
    xr.Dataset
        One data variable per component containing AI values (m/s) for
        ['000', '090', 'ver', 'geom'].
    """
    return _im_dataset(
        _arias_kernel, waveform, GEOM_COMPONENTS, name=IM.AI.value, kwargs={"dt": dt}
    )


def _duration_kernel(
    block: np.ndarray, *, dt: float, quantile_low: float, quantile_high: float
) -> np.ndarray:
    """Kernel for `significant_duration`.

    Parameters
    ----------
    block : ndarray
        A `(*lead, n_components, nt)` acceleration block (g).
    dt : float
        Timestep resolution (s).
    quantile_low : float
        Lower bound of the Arias intensity accumulation window, as a
        fraction of the total (e.g. 0.05 for Ds595).
    quantile_high : float
        Upper bound of that window (e.g. 0.95 for Ds595).

    Returns
    -------
    ndarray
        A `(*lead, len(GEOM_COMPONENTS))` array of durations (s).
    """
    components, lead = _components(block)
    comp_0, comp_90, comp_ver = components
    duration_0 = _core._significant_duration(comp_0, dt, quantile_low, quantile_high)
    duration_90 = _core._significant_duration(comp_90, dt, quantile_low, quantile_high)
    duration_ver = _core._significant_duration(
        comp_ver, dt, quantile_low, quantile_high
    )
    geom = np.sqrt(duration_0 * duration_90)
    out = np.stack([duration_0, duration_90, duration_ver, geom], axis=-1)
    return out.reshape(lead + (len(GEOM_COMPONENTS),))


def significant_duration(
    waveforms: Waveform,
    dt: float,
    percent_low: float,
    percent_high: float,
    name: str = "duration",
) -> xr.Dataset:
    """Compute significant duration based on Arias Intensity accumulation.

    Parameters
    ----------
    waveforms : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    dt : float
        Timestep resolution (s).
    percent_low : float
        Lower bound percentage (e.g., 5.0 for 5%).
    percent_high : float
        Upper bound percentage (e.g., 95.0 for 95%).
    name : str, optional
        Name of the resulting dataset.

    Returns
    -------
    xr.Dataset
        One data variable per component containing the significant duration
        (s) for ['000', '090', 'ver', 'geom'].

    Raises
    ------
    ValueError
        If the bounds do not satisfy 0 <= percent_low < percent_high <= 100.
    """
    if not 0 <= percent_low < percent_high <= 100:
        raise ValueError(
            "Need 0 <= percent_low < percent_high <= 100, "
            f"got {percent_low=}, {percent_high=}."
        )
    return _im_dataset(
        _duration_kernel,
        waveforms,
        GEOM_COMPONENTS,
        name=name,
        kwargs={
            "dt": dt,
            "quantile_low": percent_low / 100,
            "quantile_high": percent_high / 100,
        },
    )


def ds575(waveform: Waveform, dt: float) -> xr.Dataset:
    """Compute 5-75% Significant Duration (DS575) in seconds.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    dt : float
        Timestep resolution (s).

    Returns
    -------
    xr.Dataset
        One data variable per component containing duration values (s) for
        ['000', '090', 'ver', 'geom'].
    """
    return significant_duration(waveform, dt, 5, 75, IM.Ds575.value)


def ds595(waveform: Waveform, dt: float) -> xr.Dataset:
    """Compute 5-95% Significant Duration (DS595) in seconds.

    Parameters
    ----------
    waveform : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    dt : float
        Timestep resolution (s).

    Returns
    -------
    xr.Dataset
        One data variable per component containing duration values (s) for
        ['000', '090', 'ver', 'geom'].
    """
    return significant_duration(waveform, dt, 5, 95, IM.Ds595.value)


OSCILLATOR_SAMPLES_PER_PERIOD = 10
"""Minimum samples per oscillator period before a record is upsampled for pSA.

This is the conventional rule (Nigam and Jennings 1969; Boore and Goulet
2014) for resolving the peak oscillator response.
"""

_UPSAMPLE_BUDGET = 2**24
"""Samples of upsampling FFT (across all components) to hold in memory at once."""


def _nigam_jennings_coefficients(
    periods: npt.NDArray[np.float64], dt: float, damping: float = DAMPING
) -> npt.NDArray[np.float64]:
    """Exact recurrence coefficients for unit-mass SDOF oscillators.

    The oscillator equation `u'' + 2 ξ ω u' + ω² u = -a_g(t)` is integrated
    exactly over each step assuming `a_g` varies linearly between samples
    (Nigam and Jennings 1969). This is the first-order-hold discretisation of
    the state `[u, u']`, computed as the matrix exponential of the state
    matrix augmented with the load and its slope, which avoids the
    cancellation the textbook closed-form expressions suffer when `ω dt` is
    small.

    Parameters
    ----------
    periods : ndarray of float64
        Natural periods of the oscillators (s).
    dt : float
        Timestep of the ground acceleration (s).
    damping : float, optional
        Fraction of critical damping.

    Returns
    -------
    ndarray of float64
        Shape `(len(periods), 8)`, one oscillator per row, laid out as
        documented on `N_COEFFICIENTS` in `src-rust/psa.rs`. The state is
        rescaled to `[ω² u, u']` so the recurrence yields pseudo-acceleration.
    """
    w = 2 * np.pi / periods
    # Augmented state [u, u', p, p'] with load p = -a_g and constant slope p'.
    state = np.zeros((len(w), 4, 4))
    state[:, 0, 1] = 1.0
    state[:, 1, 0] = -(w**2)
    state[:, 1, 1] = -2 * damping * w
    state[:, 1, 2] = 1.0
    state[:, 2, 3] = 1.0 / dt
    transition = sp.linalg.expm(state * dt)
    # This transition matrix predicts p(n + 1) and p'(n + 1), but we only need
    # the part of the transition matrix that corresponds to the u, u'. The
    # matrix E = exp(state * dt) will have shape
    # [Φ Γ0 Γ1; 0 0 1 1; 0 0 0 1]
    # Where Φ, Γ0, Γ1 are 2 x 2 matrices. Matrix exponentiation shows [u(n + 1),
    # u'(n + 1), p(n + 1), p'(n + 1)] = E [u(n), u'(n), p(n), p'(n)].
    # Noting that p'(n) = p(n + 1) - p(n),
    # u(n+1) = Φ u(n) + Γ0 p(n) + Γ1 (p(n+1) - p(n)), with p = -a_g.
    phi = transition[:, :2, :2]
    gamma_0 = transition[:, :2, 2]
    gamma_1 = transition[:, :2, 3]
    coefficients = np.concatenate(
        [phi.reshape(-1, 4), gamma_1 - gamma_0, -gamma_1], axis=1
    )
    # Rescale the displacement row and column to pseudo-acceleration.
    coefficients[:, [1, 4, 6]] *= (w**2)[:, np.newaxis]
    coefficients[:, 2] /= w**2
    return coefficients


def _upsampling_factors(
    periods: npt.NDArray[np.float64], dt: float
) -> npt.NDArray[np.int64]:
    """Power-of-two upsampling factor giving each period enough samples.

    Parameters
    ----------
    periods : ndarray of float64
        Natural periods of the oscillators (s).
    dt : float
        Timestep of the record (s).

    Returns
    -------
    ndarray of int64
        The smallest power of two `f` with `dt / f <= period / 10`.
    """
    ratio = OSCILLATOR_SAMPLES_PER_PERIOD * dt / periods
    exponent = np.ceil(np.log2(np.maximum(ratio, 1.0)))
    return (2**exponent).astype(np.int64)


def _upsample_record(waveforms: np.ndarray, factor: int) -> np.ndarray:
    """Band-limited (sinc) interpolation of waveforms by an integer factor.

    The record is zero padded to at least twice its length so the periodic
    interpolation does not wrap the end of the record onto its start.

    Parameters
    ----------
    waveforms : ndarray
        Waveforms of shape `(..., nt)`.
    factor : int
        Upsampling factor.

    Returns
    -------
    ndarray
        Shape `(..., (nt - 1) * factor + 1)`, spanning the same time interval
        and preserving the original samples.
    """
    nt = waveforms.shape[-1]
    padded = np.zeros(waveforms.shape[:-1] + (sp.fft.next_fast_len(2 * nt, real=True),))
    padded[..., :nt] = waveforms
    upsampled = sp.signal.resample(padded, padded.shape[-1] * factor, axis=-1)
    return upsampled[..., : (nt - 1) * factor + 1]


def _psa_kernel(
    block: np.ndarray,
    *,
    periods: npt.NDArray[np.float64],
    dt: float,
) -> np.ndarray:
    """Kernel for `pseudo_spectral_acceleration`.

    Parameters
    ----------
    block : np.ndarray
        A block of stations to solve pSA for.
    periods : np.ndarray of float64
        Periods to solve pSA with.
    dt : float
        Shared station timestep.

    Returns
    -------
    np.ndarray
        A chunk of solved pSA values.
    """
    components, lead = _components(block)
    n_stations, nt = components.shape[1:]
    factors = _upsampling_factors(periods, dt)
    groups = {
        factor: _nigam_jennings_coefficients(periods[factors == factor], dt / factor)
        for factor in np.unique(factors)
    }
    max_factor = int(factors.max(initial=1))
    batch = (
        n_stations
        if max_factor == 1
        else max(1, _UPSAMPLE_BUDGET // (len(components) * 2 * nt * max_factor))
    )
    psa = np.empty((n_stations, len(periods), len(ROTD_COMPONENTS)))
    for start in range(0, n_stations, batch):
        stations = slice(start, start + batch)
        original = components[:, stations]
        upsampled = (
            _upsample_record(original, max_factor) if max_factor > 1 else original
        )
        for factor, coefficients in groups.items():
            # Keep the original samples exactly rather than their
            # interpolated round trip.
            chunk = original if factor == 1 else upsampled[..., :: max_factor // factor]
            comp_0, comp_90, comp_ver = chunk
            psa[stations, factors == factor] = _core._psa(
                comp_0, comp_90, comp_ver, coefficients
            )
    return psa.reshape(lead + (len(periods), len(ROTD_COMPONENTS)))


def pseudo_spectral_acceleration(
    waveforms: Waveform,
    periods: npt.ArrayLike,
    dt: float,
) -> xr.Dataset:
    """Compute pseudo-spectral acceleration (PSA) statistics.

    Calculates PSA for single-degree-of-freedom oscillators across various
    periods.

    Parameters
    ----------
    waveforms : Waveform
        Acceleration waveforms (g) with shape (n_components, n_stations, nt).
    periods : array_like
        Natural periods of the oscillators (s). Must be strictly positive
        and finite.
    dt : float
        Timestep resolution of the waveforms (s).

    Returns
    -------
    xr.Dataset
        One data variable per component in `ROTD_COMPONENTS`, each with a
        `period` dimension: PSA for
        ['000', '090', 'ver', 'geom', 'rotd0', 'rotd50', 'rotd100'], then
        `rotd0_orientation` and `rotd100_orientation` holding the angle
        (degrees) at which RotD0 and RotD100 occur.

    Raises
    ------
    ValueError
        If any period is not strictly positive and finite.
    """
    periods = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    if not np.all(np.isfinite(periods) & (periods > 0)):
        raise ValueError("periods must be strictly positive and finite.")
    return _im_dataset(
        _psa_kernel,
        waveforms,
        ROTD_COMPONENTS,
        name=IM.pSA.value,
        extra_dims={"period": periods},
        kwargs={"periods": periods, "dt": dt},
    )


def _smooth_spectra(
    spectra: npt.NDArray[np.float64], smoothing: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Smooth amplitude spectra onto the output frequencies.

    Any number of threads may call this at once: those beyond what OpenBLAS can
    serve wait their turn.

    Parameters
    ----------
    spectra : ndarray of float
        Amplitude spectra of shape `(..., n_bins)`.
    smoothing : ndarray of float
        The `(n_freqs, n_bins)` smoothing and interpolation matrix.

    Returns
    -------
    ndarray of float
        The smoothed spectra, of shape `(..., n_freqs)`.
    """
    with _BLAS_CALLERS:
        return spectra @ smoothing.T


def _fas_rotd(
    spectrum_0: npt.NDArray[np.complex128],
    spectrum_90: npt.NDArray[np.complex128],
    smoothing: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """RotD statistics of the smoothed FAS of one station.

    The horizontal pair rotated to an angle has the spectrum
    `cos(angle) * spectrum_0 + sin(angle) * spectrum_90`, so the record is
    transformed once and rotated in the frequency domain. Each rotated
    amplitude spectrum is smoothed like the `000` and `090` components, then
    the statistics are taken over the angles at every output frequency.

    Parameters
    ----------
    spectrum_0 : ndarray of complex
        Fourier spectrum of the 0° component, shape `(n_bins,)`.
    spectrum_90 : ndarray of complex
        Fourier spectrum of the 90° component, shape `(n_bins,)`.
    smoothing : ndarray of float
        The `(n_freqs, n_bins)` smoothing and interpolation matrix.

    Returns
    -------
    ndarray of float
        An `(n_freqs, 5)` array: RotD0, RotD50 and RotD100, then the angles
        (degrees) at which RotD0 and RotD100 occur. A tie takes the lowest
        angle. A frequency whose spectrum is not finite is NaN throughout.
    """
    n_freqs, n_bins = smoothing.shape
    rotated = np.empty((len(ROTD_ANGLES), n_freqs), dtype=np.float64)
    block = max(1, ROTD_BLOCK_BYTES // (n_bins * np.complex128().itemsize))
    for start in range(0, len(ROTD_ANGLES), block):
        angles = ROTD_ANGLES[start : start + block, np.newaxis]
        amplitudes = np.abs(np.cos(angles) * spectrum_0 + np.sin(angles) * spectrum_90)
        rotated[start : start + block] = _smooth_spectra(amplitudes, smoothing)

    lowest = rotated.argmin(axis=0)
    highest = rotated.argmax(axis=0)
    stats = np.stack(
        [
            rotated.min(axis=0),
            # An even number of angles, so this is the mean of the central pair.
            np.median(rotated, axis=0),
            rotated.max(axis=0),
            lowest.astype(np.float64),
            highest.astype(np.float64),
        ],
        axis=-1,
    )
    # argmin and argmax point at a NaN where there is one, but there is no
    # orientation to report there.
    stats[np.isnan(rotated).any(axis=0)] = np.nan
    return stats


def _fas_kernel(
    block: np.ndarray,
    *,
    dt: float,
    n_fft: int,
    smoothing: npt.NDArray[np.float64],
) -> np.ndarray:
    """Kernel for `fourier_amplitude_spectra`.

    Parameters
    ----------
    block : ndarray
        A `(*lead, n_components, nt)` acceleration block (g).
    dt : float
        Timestep resolution (s).
    n_fft : int
        Length the record is zero-padded to before the real FFT.
    smoothing : ndarray of float
        The `(n_freqs, n_bins)` matrix from
        `konno_ohmachi.interpolated_smoothing_matrix`, which smooths an `rfft`
        spectrum and interpolates it onto the output frequencies.

    Returns
    -------
    ndarray
        A `(*lead, n_freqs, len(FAS_COMPONENTS))` array: Fourier amplitudes
        and RotD orientations laid out as `ROTD_COMPONENTS`, then EAS.
    """
    components, lead = _components(block)
    n_components, rows, _ = components.shape
    n_freqs, n_fa = smoothing.shape

    fourier = np.empty((n_components, rows, n_fa), dtype=np.complex128)
    for index in range(n_components):
        fourier[index] = np.fft.rfft(components[index], n=n_fft, axis=-1) * dt

    # RotD is the only statistic that needs the phase, so it is taken first and
    # the complex spectra freed before the amplitude arrays are built. Holding
    # both would dominate the peak memory of a chunk of many stations.
    rotd = np.empty((rows, n_freqs, 5), dtype=np.float64)
    for row in range(rows):
        rotd[row] = _fas_rotd(
            fourier[Component.COMP_0, row], fourier[Component.COMP_90, row], smoothing
        )
    spectra = np.abs(fourier)
    del fourier

    # EAS is computed from the *unsmoothed* spectrum to avoid distortion of
    # inter-frequency correlations, then smoothed alongside 000/090/ver.
    eas_unsmoothed = np.sqrt(
        0.5
        * (np.square(spectra[Component.COMP_0]) + np.square(spectra[Component.COMP_90]))
    )
    spectra_and_eas = np.concatenate([spectra, eas_unsmoothed[np.newaxis]], axis=0)

    smoothed = _smooth_spectra(spectra_and_eas, smoothing)

    geom = np.sqrt(smoothed[Component.COMP_0] * smoothed[Component.COMP_90])
    peaks = np.stack([smoothed[0], smoothed[1], smoothed[2], geom], axis=-1)
    out = np.concatenate([peaks, rotd, smoothed[3][..., np.newaxis]], axis=-1)
    return out.reshape(lead + (n_freqs, len(FAS_COMPONENTS)))


def fourier_amplitude_spectra(
    waveforms: Waveform,
    dt: float,
    freqs: npt.ArrayLike,
    bandwidth: float = konno_ohmachi.DEFAULT_BANDWIDTH,
) -> xr.Dataset:
    """Compute Fourier Amplitude Spectrum (FAS) of seismic waveforms.

    Parameters
    ----------
    waveforms : Waveform
        Waveform array (g) with shape `(n_components, n_stations, n_timesteps)`.
    dt : float
        Timestep resolution of the waveforms (s).
    freqs : array_like
        Frequencies at which to compute FAS (Hz). Must be non-negative and
        finite.
    bandwidth : float, optional
        Bandwidth of the Konno-Ohmachi smoothing window. Lower values smooth
        more strongly.

    Returns
    -------
    xr.Dataset
        One data variable per component in `FAS_COMPONENTS`, each with a
        `frequency` dimension: FAS values for `['000', '090', 'ver', 'geom',
        'rotd0', 'rotd50', 'rotd100']`, then `rotd0_orientation` and
        `rotd100_orientation` holding the angle (degrees) at which RotD0 and
        RotD100 occur, then `eas`.

    Notes
    -----
    The RotD components are taken over the smoothed amplitude spectra of the
    horizontal pair rotated through 0, 1, ..., 179 degrees. EAS does not depend
    on the orientation of the horizontal axes, and RotD50 is at most EAS.

    Raises
    ------
    ValueError
        If any frequency is negative or not finite.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    if not np.all(np.isfinite(freqs) & (freqs >= 0)):
        raise ValueError("freqs must be non-negative and finite.")
    waveform = _as_waveform(waveforms)

    nyquist_frequency = 1 / (2 * dt)
    if freqs.size and freqs.max() > nyquist_frequency:
        warnings.warn(
            RuntimeWarning(
                f"Attempting to compute FAS for frequencies above Nyquist frequency {nyquist_frequency:.2e} Hz. Results only include frequencies at or below Nyquist frequency {nyquist_frequency:.2e} Hz."
            ),
        )
        freqs = freqs[freqs <= nyquist_frequency]

    n_fft = 2 ** int(np.ceil(np.log2(waveform.sizes["time"])))
    n_bins = n_fft // 2 + 1
    # The rfft bins are `n_fft * dt` apart, so this is each output frequency in
    # fractional bins. The clip only absorbs rounding at the Nyquist frequency.
    positions = np.clip(freqs * (n_fft * dt), 0, n_bins - 1)
    # Smoothing every bin and then interpolating onto `freqs` are both linear,
    # so they are applied as one `(len(freqs), n_bins)` matrix.
    smoothing = konno_ohmachi.interpolated_smoothing_matrix(
        n_bins, positions, bandwidth
    )

    return _im_dataset(
        _fas_kernel,
        waveform,
        FAS_COMPONENTS,
        name=IM.FAS.value,
        extra_dims={"frequency": freqs},
        kwargs={
            "dt": dt,
            "n_fft": n_fft,
            "smoothing": smoothing,
        },
    )


# Worden et al. (2012) PGV -> MMI coefficients (Table 1, PGV in cm/s).
_WORDEN_PGV_C1 = 3.78
_WORDEN_PGV_C2 = 1.47
_WORDEN_PGV_C3 = 2.89
_WORDEN_PGV_C4 = 3.16
_WORDEN_PGV_T1 = 0.53
"""Break point in log10(PGV), where the two linear segments meet (MMI ≈ 4.56)."""
MMI_RANGE = (1.0, 10.0)
"""Bounds the Worden et al. (2012) MMI is clipped to, as ShakeMap does."""


def _worden_mmi_kernel(pgv: np.ndarray) -> np.ndarray:
    """Kernel for `worden_mmi`: elementwise PGV (cm/s) to MMI.

    Parameters
    ----------
    pgv : ndarray
        PGV values (cm/s), any shape.

    Returns
    -------
    ndarray
        MMI values, same shape as `pgv`, clipped to `MMI_RANGE`.
    """
    # PGV = 0 gives log10 = -inf, which clips to the lower MMI bound.
    with np.errstate(divide="ignore"):
        log_pgv = np.log10(np.asarray(pgv, dtype=np.float64))
    mmi = np.where(
        log_pgv <= _WORDEN_PGV_T1,
        _WORDEN_PGV_C1 + _WORDEN_PGV_C2 * log_pgv,
        _WORDEN_PGV_C3 + _WORDEN_PGV_C4 * log_pgv,
    )
    return np.clip(mmi, *MMI_RANGE)


def worden_mmi(pgv: xr.DataArray) -> xr.DataArray:
    """Compute Modified Mercalli Intensity from PGV (Worden et al. 2012).

    Uses the bilinear PGV ground-motion-to-intensity conversion equation of
    Worden et al. (2012), without the optional magnitude/distance terms:

        MMI = 3.78 + 1.47 log10(PGV)   if log10(PGV) <= 0.53
        MMI = 2.89 + 3.16 log10(PGV)   otherwise

    The result is clipped to `MMI_RANGE`, so zero PGV maps to MMI 1. NaN PGV
    propagates to NaN MMI. Worden et al. regressed against the larger
    horizontal component, but the conversion is applied elementwise to
    whatever components `pgv` holds.

    The computation is elementwise and lazy for dask-backed input: chunks are
    preserved and nothing is computed until the caller asks.

    Parameters
    ----------
    pgv : xr.DataArray
        Precomputed PGV (cm/s) of any shape, such as one data variable of the
        `peak_ground_velocity` dataset, or several of its components stacked
        with `Dataset.to_dataarray("component")` (drop `rotd0_orientation` and
        `rotd100_orientation` first; they are angles, not PGV).

    Returns
    -------
    xr.DataArray
        MMI with the same dims, coords and chunks as `pgv`, named `MMI`.

    References
    ----------
    Worden, C. B., Gerstenberger, M. C., Rhoades, D. A. and Wald, D. J.
    (2012). Probabilistic relationships between ground-motion parameters and
    Modified Mercalli intensity in California. Bulletin of the Seismological
    Society of America, 102(1), 204-221. https://doi.org/10.1785/0120110156
    """
    mmi = xr.apply_ufunc(
        _worden_mmi_kernel,
        pgv,
        keep_attrs=False,
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    return mmi.rename("MMI")


def worden_mmi_from_pgv(pgv: xr.Dataset) -> xr.Dataset:
    """Convert a `peak_ground_velocity` dataset to MMI, component by component.

    Applies `worden_mmi` to every PGV component of the dataset. The RotD
    orientation variables are angles, not PGV, so they are dropped.

    Parameters
    ----------
    pgv : xr.Dataset
        PGV (cm/s), one data variable per component, as returned by
        `peak_ground_velocity`. May be dask-backed.

    Returns
    -------
    xr.Dataset
        MMI with the same components (minus the orientations), dims, coords
        and chunks as `pgv`, with `attrs["name"]` set to `MMI`.
    """
    orientations = [
        name for name in pgv.data_vars if str(name).endswith("_orientation")
    ]
    mmi = pgv.drop_vars(orientations).map(worden_mmi)
    mmi.attrs = {"name": IM.MMI.value}
    return mmi
