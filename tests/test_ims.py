"""Test cases for intensity measure implementations."""

import functools
import re
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dask.array as da
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import scipy as sp
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as nst
from numpy.testing import assert_array_almost_equal, assert_array_equal
from pytest import Metafunc

from IM import (
    im_calculation,
    ims,
    konno_ohmachi,
    snr_calculation,
    waveform_reading,
)


@pytest.fixture
def sample_time() -> npt.NDArray[np.float64]:
    return np.arange(0, 1, 0.01, dtype=np.float64)


@pytest.fixture
def sample_waveforms() -> npt.NDArray[np.float64]:
    """Generate sample waveform data in (n_components, n_stations, nt) shape."""
    t = np.arange(0, 1, 0.01, dtype=np.float64)
    freq = 5.0
    stations = 2

    acc_0 = np.sin(2 * np.pi * freq * t)
    acc_90 = 2 * np.cos(2 * np.pi * freq * t)
    acc_ver = 0.5 * np.sin(2 * np.pi * freq * t)

    waveforms = np.zeros((3, stations, len(t)), dtype=np.float64)
    for i in range(stations):
        waveforms[ims.Component.COMP_0, i, :] = acc_0
        waveforms[ims.Component.COMP_90, i, :] = acc_90
        waveforms[ims.Component.COMP_VER, i, :] = acc_ver

    return waveforms


@pytest.fixture
def sample_periods() -> npt.NDArray[np.float64]:
    """Generate sample periods for PSA calculation."""
    return np.array([0.1, 0.2, 0.5, 1.0], dtype=np.float64)


def _to_dask(waveform: npt.NDArray[np.float64], station_chunk: int) -> xr.DataArray:
    """Wrap a bare waveform array as a dask-backed DataArray with real station
    names, chunked over `station` only (component/time as single chunks)."""
    n_stations = waveform.shape[1]
    return xr.DataArray(
        da.from_array(
            waveform, chunks=(waveform.shape[0], station_chunk, waveform.shape[2])
        ),
        dims=("component", "station", "time"),
        coords={"station": [f"stat_{i}" for i in range(n_stations)]},
        attrs={"units": "g"},
    )


# NOTE: The following unit tests PGA and PGV exist because there is no direct implementation of PGA/PGV in the rust code.


@pytest.mark.parametrize(
    "comp_0,expected_pga",
    [
        (np.ones((10,), dtype=np.float64), 1),
        (np.linspace(0, 1, num=10, dtype=np.float64) ** 2, 1),
        (2 * np.sin(np.linspace(0, 2 * np.pi, 50)) - 1, 3),
    ],
)
def test_pga(comp_0: npt.NDArray[np.float64], expected_pga: float) -> None:
    # Shape (n_comp, n_stat, nt)
    waveforms = np.zeros((3, 1, len(comp_0)), dtype=np.float64)
    waveforms[ims.Component.COMP_0, 0, :] = comp_0
    result = ims.peak_ground_acceleration(waveforms)
    assert result.attrs["name"] == "PGA"
    assert np.isclose(result["000"].item(), expected_pga, atol=1e-3)


@pytest.mark.parametrize(
    "comp_0,t_max,expected_pgv",
    [
        (np.ones((100,), dtype=np.float64), 1, 981),
        (np.linspace(0, 1, num=100, dtype=np.float64) ** 2, 1, 981 / 3),
        (
            2 * np.sin(np.linspace(0, 2 * np.pi, num=100, dtype=np.float64)) - 1,
            2 * np.pi,
            981 * 2 * np.pi,
        ),
    ],
)
def test_pgv(
    comp_0: npt.NDArray[np.float64], t_max: float, expected_pgv: float
) -> None:
    waveforms = np.zeros((3, 1, len(comp_0)), dtype=np.float64)
    waveforms[ims.Component.COMP_0, 0, :] = comp_0
    dt = t_max / (len(comp_0) - 1)
    result = ims.peak_ground_velocity(waveforms, dt)
    assert result.attrs["name"] == "PGV"
    assert np.isclose(result["000"].item(), expected_pgv, atol=0.1)


# CAV5 is partly a python function, so we test expected CAV5 results. CAV tests are in rust.
@pytest.mark.parametrize(
    "comp_0,t_max,expected_cav5",
    [
        (np.ones((100,), dtype=np.float64), 1, 9.81),
        (
            np.linspace(0, 1, num=100, dtype=np.float64) ** 2,
            1,
            9.81 / 3 * (1 - np.sqrt(5 / 981) ** 3),
        ),
    ],
)
def test_cav5(
    comp_0: npt.NDArray[np.float64], t_max: float, expected_cav5: float
) -> None:
    waveforms = np.zeros((3, 1, len(comp_0)), dtype=np.float64)
    waveforms[ims.Component.COMP_0] = comp_0
    dt = t_max / (len(comp_0) - 1)

    result = ims.cumulative_absolute_velocity(waveforms, dt, threshold=5)
    assert result.attrs["name"] == "CAV5"
    assert np.isclose(result["000"].item(), expected_cav5, atol=0.1)


def test_cav_name_depends_on_threshold(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """threshold=0 is falsy, so it must name the result CAV, not CAV5."""
    assert (
        ims.cumulative_absolute_velocity(sample_waveforms, 0.01).attrs["name"] == "CAV"
    )
    assert (
        ims.cumulative_absolute_velocity(sample_waveforms, 0.01, threshold=0).attrs[
            "name"
        ]
        == "CAV"
    )
    assert (
        ims.cumulative_absolute_velocity(sample_waveforms, 0.01, threshold=5).attrs[
            "name"
        ]
        == "CAV5"
    )
    assert (
        ims.cumulative_absolute_velocity(sample_waveforms, 0.01, threshold=10).attrs[
            "name"
        ]
        == "CAV10"
    )


@pytest.mark.slow
def test_fas_benchmark() -> None:
    data_array_ffp = Path(__file__).parent / "resources" / "fas_benchmark.nc"
    if not data_array_ffp.exists():
        pytest.skip("Benchmark file missing")
    data = xr.open_dataarray(data_array_ffp)

    data_dir = Path(__file__).parent.parent / "examples" / "resources"

    dt, waveform = waveform_reading.read_ascii(
        data_dir / "2024p950420_MWFS_HN_20.000",
        data_dir / "2024p950420_MWFS_HN_20.090",
        data_dir / "2024p950420_MWFS_HN_20.ver",
    )
    waveform = np.ascontiguousarray(np.moveaxis(waveform, -1, 0))
    # Input: (n_stations, nt, n_components) as per fourier_amplitude_spectra logic
    # `fas_benchmark.nc` was generated with pykooh at bandwidth 40 in Jan 2025 --
    # the only FAS reference in the repo not produced by this code. Pinned so a
    # change of `DEFAULT_BANDWIDTH` cannot cost us it.
    fas_result_ims = ims.fourier_amplitude_spectra(
        waveform, dt, data.frequency.values, bandwidth=40.0
    )

    # Relative, not `decimal=5`: FAS values here peak at 3.3e-5, so an absolute
    # tolerance of 5e-6 is a ~9% relative one, and it passed throughout a 34%
    # smoothing-convention regression.
    for component in ("000", "090", "ver", "geom"):
        assert fas_result_ims[component].values == pytest.approx(
            data.sel(component=component).values, rel=1e-4
        )


@pytest.mark.xfail(
    strict=True,
    reason="EAS is 8.6% off the Jan-2025 reference while 000/090/ver/geom agree "
    "to 2e-6. Predates the smoothing-convention fix and looks like a change in "
    "how EAS is built (combined unsmoothed, then smoothed). Unresolved.",
)
def test_fas_eas_benchmark() -> None:
    """EAS against the same benchmark, at the same tolerance as every other component.

    Held at `rel=1e-4` deliberately. A loosened tolerance here would pass at any
    drift under its own bound and quietly retire the only independent EAS
    reference in the repo; `strict=True` means this flips to a failure the
    moment the definition is settled.
    """
    data_array_ffp = Path(__file__).parent / "resources" / "fas_benchmark.nc"
    data = xr.open_dataarray(data_array_ffp)
    data_dir = Path(__file__).parent.parent / "examples" / "resources"
    dt, waveform = waveform_reading.read_ascii(
        data_dir / "2024p950420_MWFS_HN_20.000",
        data_dir / "2024p950420_MWFS_HN_20.090",
        data_dir / "2024p950420_MWFS_HN_20.ver",
    )
    waveform = np.ascontiguousarray(np.moveaxis(waveform, -1, 0))
    fas = ims.fourier_amplitude_spectra(
        waveform, dt, data.frequency.values, bandwidth=40.0
    )

    assert fas["eas"].values == pytest.approx(
        data.sel(component="eas").values, rel=1e-4
    )


def test_fas_multiple_stations_benchmark() -> None:
    """Compare benchmark FAS calculation with multiple stations against current implementation."""
    # Load the data array
    data_array_ffp = Path(__file__).parent / "resources" / "fas_benchmark.nc"
    data = xr.open_dataarray(data_array_ffp)

    # Read the example waveform
    data_dir = Path(__file__).parent.parent / "examples" / "resources"
    comp_000_ffp = data_dir / "2024p950420_MWFS_HN_20.000"
    comp_090_ffp = data_dir / "2024p950420_MWFS_HN_20.090"
    comp_ver_ffp = data_dir / "2024p950420_MWFS_HN_20.ver"

    # Read the files to a waveform array that's readable by IM Calculation
    dt, waveform = waveform_reading.read_ascii(comp_000_ffp, comp_090_ffp, comp_ver_ffp)
    waveform = np.ascontiguousarray(np.moveaxis(waveform, -1, 0))
    # Duplicate the waveform array to simulate multiple stations (2 stations)
    duplicated_array = np.tile(waveform, (1, 2, 1))

    # Compute the Fourier Amplitude Spectra
    fas_result_ims = ims.fourier_amplitude_spectra(
        duplicated_array, dt, data.frequency, bandwidth=40.0
    )

    # Compare the results
    for component in data.component.values:
        expected = data.sel(component=component)[0, :]
        for station in range(2):
            assert_array_almost_equal(
                fas_result_ims[str(component)].isel(station=station).values,
                expected,
                decimal=5,
            )


@pytest.mark.slow
def test_snr_benchmark() -> None:
    """Compare benchmark SNR calculation against current implementation."""
    # Load the DataFrame
    benchmark_ffp = Path(__file__).parent / "resources" / "snr_benchmark.csv"
    data = pd.read_csv(benchmark_ffp, index_col=0)

    # Read the example waveform
    data_dir = Path(__file__).parent.parent / "examples" / "resources"
    comp_000_ffp = data_dir / "2024p950420_MWFS_HN_20.000"
    comp_090_ffp = data_dir / "2024p950420_MWFS_HN_20.090"
    comp_ver_ffp = data_dir / "2024p950420_MWFS_HN_20.ver"

    # Read the files to a waveform array that's readable by IM Calculation
    dt, waveform = waveform_reading.read_ascii(comp_000_ffp, comp_090_ffp, comp_ver_ffp)
    waveform = np.ascontiguousarray(np.moveaxis(waveform, -1, 0))

    # Index of the start of the P-wave
    tp = 3170

    # Compute the SNR
    snr_result_ims, _, _, _, _ = snr_calculation.calculate_snr(waveform, dt, tp)

    assert snr_result_ims.values.astype(float) == pytest.approx(
        data.values.astype(float), rel=1e-5
    )


def test_snr_pure_noise_reads_one() -> None:
    """Stationary noise has SNR near 1 even when the windows differ in length."""
    rng = np.random.default_rng(3)
    nt, tp, dt = 60000, 5000, 0.01
    waveform = rng.normal(size=(3, 1, nt))
    freqs = np.logspace(0, 1.3, 20)

    result = snr_calculation.calculate_snr(waveform, dt, tp, frequencies=freqs)

    assert result.signal_duration / result.noise_duration > 10
    assert np.median(result.snr_df.values) == pytest.approx(1.0, abs=0.15)


def test_snr_noise_duration_in_seconds() -> None:
    """A noise window under 1s (in seconds, not samples) must raise."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 1000))
    dt = 0.01

    # tp = 50 samples * dt = 0.01s is only 0.5s of noise, well under 1s.
    with pytest.raises(ValueError):
        snr_calculation.calculate_snr(waveform, dt, tp=50)


@pytest.mark.parametrize("tp", [0, -1, 1000, 1200])
def test_snr_tp_validated_against_record_length(tp: int) -> None:
    """tp must be validated against the number of samples in the waveform."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 1000))
    dt = 0.01

    with pytest.raises(ValueError):
        snr_calculation.calculate_snr(waveform, dt, tp=tp)


@pytest.mark.parametrize(
    "shape",
    [
        (3, 2, 2000),  # multiple stations would be silently truncated
        (1, 2000, 3),  # read_ascii layout
        (2000, 3),  # 2D layout
        (2, 1, 2000),  # wrong number of components
    ],
)
def test_snr_rejects_unsupported_waveform_shape(shape: tuple[int, ...]) -> None:
    """calculate_snr only accepts a single-station (3, 1, nt) waveform, and
    the error message states the expected layout and the shape it was given."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=shape)

    expected_message = (
        "waveform must have shape (3, 1, nt) (components, a single station, "
        f"time), but has shape {shape}"
    )
    with pytest.raises(ValueError, match=rf"^{re.escape(expected_message)}$"):
        snr_calculation.calculate_snr(waveform, 0.01, tp=500)


def test_snr_accepts_single_station_waveform() -> None:
    """A (3, 1, nt) waveform is accepted and yields one column per component."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 2000))

    result = snr_calculation.calculate_snr(waveform, 0.01, tp=500)

    assert list(result.snr_df.columns) == ["000", "090", "ver"]


@pytest.mark.parametrize("tp", [0, 1000])
def test_snr_tp_out_of_range_error_message(tp: int) -> None:
    """tp outside (0, nt) is rejected by the tp check, with a message naming tp."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 1000))

    with pytest.raises(
        ValueError, match=rf"tp \({tp}\) must be between 0 and nt \(1000\)"
    ):
        snr_calculation.calculate_snr(waveform, 0.01, tp=tp)


@pytest.mark.parametrize(
    ("tp", "dt"),
    [
        (1, 0.01),  # smallest valid index, but only 0.01s of noise
        (99, 0.01),  # 0.99s of noise
    ],
)
def test_snr_short_noise_error_message(tp: int, dt: float) -> None:
    """A valid tp with under 1s of noise fails the noise-duration check."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 1000))

    with pytest.raises(ValueError, match=r"^Noise duration is less than 1s$"):
        snr_calculation.calculate_snr(waveform, dt, tp=tp)


@pytest.mark.parametrize("tp", [100, 150])
def test_snr_accepts_noise_of_at_least_one_second(tp: int) -> None:
    """Exactly 1s (and 1.5s) of noise is enough to compute the SNR."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 2000))

    result = snr_calculation.calculate_snr(waveform, 0.01, tp=tp)

    assert result.noise_duration == pytest.approx(tp * 0.01)
    assert np.all(np.isfinite(result.snr_df.values))


@pytest.mark.parametrize(
    ("tp", "expected_signal_npts"),
    [
        # tp_extra = ceil((2000 - 500) / 19) = 79, signal starts at 500 - 79.
        (500, 2000 - (500 - 79)),
        # tp_extra = ceil((2000 - 100) / 19) = 100, signal starts at index 0.
        (100, 2000),
        # tp_extra = ceil((2000 - 50) / 19) = 103 > tp, signal clamped to index 0.
        (50, 2000),
    ],
)
def test_snr_signal_and_noise_durations(tp: int, expected_signal_npts: int) -> None:
    """Signal window starts tp_extra samples before tp (clamped at 0)."""
    rng = np.random.default_rng(0)
    waveform = rng.normal(size=(3, 1, 2000))
    dt = 0.02

    result = snr_calculation.calculate_snr(waveform, dt, tp=tp)

    assert result.signal_duration == pytest.approx(expected_signal_npts * dt)
    assert result.noise_duration == pytest.approx(tp * dt)


def test_snr_outputs_match_fas_of_tapered_windows() -> None:
    """The FAS and SNR outputs are built from the tapered signal and noise
    windows, using the requested Konno-Ohmachi bandwidth."""
    rng = np.random.default_rng(1)
    nt, tp, dt = 2000, 500, 0.01
    waveform = rng.normal(size=(3, 1, nt))
    # Make the signal stronger than the noise so the SNR is meaningful.
    waveform[:, :, tp:] *= 10
    freqs = np.logspace(-0.5, 1.3, 25)
    bandwidth = 20.0

    result = snr_calculation.calculate_snr(
        waveform, dt, tp, frequencies=freqs, bandwidth=bandwidth
    )

    signal_start = tp - int(np.ceil((nt - tp) / 19))
    signal = waveform[:, :, signal_start:]
    noise = waveform[:, :, :tp]
    signal = signal * sp.signal.windows.tukey(signal.shape[-1], alpha=0.05)
    noise = noise * sp.signal.windows.tukey(noise.shape[-1], alpha=0.05)
    components = ["000", "090", "ver"]
    expected_signal = (
        ims.fourier_amplitude_spectra(signal, dt, freqs, bandwidth)[components]
        .isel(station=0, drop=True)
        .to_dataframe()
    )
    expected_noise = (
        ims.fourier_amplitude_spectra(noise, dt, freqs, bandwidth)[components]
        .isel(station=0, drop=True)
        .to_dataframe()
    )
    signal_duration = (nt - signal_start) * dt
    noise_duration = tp * dt

    assert isinstance(result.fas_signal_df, pd.DataFrame)
    assert isinstance(result.fas_noise_df, pd.DataFrame)
    pd.testing.assert_frame_equal(result.fas_signal_df, expected_signal)
    pd.testing.assert_frame_equal(result.fas_noise_df, expected_noise)
    assert result.signal_duration == pytest.approx(signal_duration)
    assert result.noise_duration == pytest.approx(noise_duration)
    pd.testing.assert_frame_equal(
        result.snr_df,
        (expected_signal / expected_noise) * np.sqrt(noise_duration / signal_duration),
    )

    # The bandwidth argument actually changes the smoothing.
    default_bandwidth = snr_calculation.calculate_snr(
        waveform, dt, tp, frequencies=freqs
    )
    assert not np.allclose(
        default_bandwidth.fas_signal_df.values, result.fas_signal_df.values
    )
    assert not np.allclose(
        default_bandwidth.fas_noise_df.values, result.fas_noise_df.values
    )


def test_snr_silent_noise_gives_inf_and_nan_without_warnings() -> None:
    """Zero noise yields inf SNR (and NaN where the signal is also zero)
    without emitting divide-by-zero or invalid-value warnings."""
    rng = np.random.default_rng(0)
    nt, tp, dt = 2000, 500, 0.01
    waveform = np.zeros((3, 1, nt))
    # Only the 000 component has signal (well after the signal window start).
    waveform[0, 0, 600:] = rng.normal(size=nt - 600)
    freqs = np.logspace(-1, 1, 20)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = snr_calculation.calculate_snr(waveform, dt, tp, frequencies=freqs)

    assert np.all(np.isposinf(result.snr_df["000"].to_numpy(dtype=np.float64)))
    assert np.all(np.isnan(result.snr_df["090"].values))
    assert np.all(np.isnan(result.snr_df["ver"].values))


def _benchmarked_components(im: str, components: list[str]) -> list[str]:
    """Components of an IM the benchmark files hold reference values for.

    The benchmarks predate RotD for FAS and hold NaN there. Those components
    are covered by test_fas_rotd_matches_rotating_the_waveform instead.
    """
    if not im.startswith(ims.IM.FAS.value):
        return components
    return [component for component in components if not component.startswith("rotd")]


def test_all_ims_benchmark() -> None:
    """Compare benchmark IM calculation against current implementation."""
    # Load the DataFrame
    benchmark_ffp = Path(__file__).parent / "resources" / "im_benchmark.csv"
    data = pd.read_csv(benchmark_ffp, index_col=0)

    # Read the example waveform
    data_dir = Path(__file__).parent.parent / "examples" / "resources"
    comp_000_ffp = data_dir / "2024p950420_MWFS_HN_20.000"
    comp_090_ffp = data_dir / "2024p950420_MWFS_HN_20.090"
    comp_ver_ffp = data_dir / "2024p950420_MWFS_HN_20.ver"

    # Read the files to a waveform array that's readable by IM Calculation
    dt, waveform = waveform_reading.read_ascii(comp_000_ffp, comp_090_ffp, comp_ver_ffp)

    # Calculate the intensity measures
    result = im_calculation.calculate_ims(
        waveform,
        dt,
    )

    # The benchmark predates the RotD orientation components and has no
    # reference angles to compare against; those are covered by
    # test_rotd_orientations_match_a_direct_angle_sweep instead. MMI is a
    # closed-form function of PGV with no independent reference values.
    components = [component for component in result.index if component in data.index]
    for im in result.columns.drop(ims.IM.MMI.value):
        rows = _benchmarked_components(im, components)
        assert result.loc[rows, im].values == pytest.approx(
            data.loc[rows, im].values, abs=5e-4, rel=0.01, nan_ok=True
        ), (
            f"Results for {im} do not match!\n{result}"
        )  # 5e-6 implies rounding to five decimal places


def test_calculate_ims_accepts_2d_waveform() -> None:
    """A (nt, 3) waveform should give the same result as (1, nt, 3)."""
    waveform = np.random.default_rng(0).normal(size=(1, 2000, 3)) * 0.1

    result_3d = im_calculation.calculate_ims(waveform, 0.01, [ims.IM.PGA])
    result_2d = im_calculation.calculate_ims(waveform[0], 0.01, [ims.IM.PGA])

    pd.testing.assert_frame_equal(result_3d, result_2d)


def test_calculate_ims_rejects_multiple_stations() -> None:
    """calculate_ims only supports a single station's waveform."""
    waveform = np.random.default_rng(0).normal(size=(2, 2000, 3)) * 0.1

    with pytest.raises(ValueError, match="single station"):
        im_calculation.calculate_ims(waveform, 0.01, [ims.IM.PGA])


# Assuming these are imported from your project context
# from your_module import waveform_reading, ims, im_calculation, BENCHMARK_CASES


def save_diff_html(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
    output_path: Path,
    title: str = "DataFrame Difference",
) -> None:
    """
    Generates an HTML file highlighting differences between two dataframes.

    Cells are colored based on the relative difference:
    - >= 20%: Bold White on Red
    - > 0%: Black on Salmon
    - <= -20%: Bold White on Blue
    - < 0%: Black on Light Blue
    - No change / small change: Grey text
    """
    # Align dataframes to ensure dimensions match
    df_old, df_new = df_old.align(df_new, join="outer", axis=None)

    # Calculate differences
    diff_abs = df_new - df_old

    # Calculate relative difference safely
    with np.errstate(divide="ignore", invalid="ignore"):
        diff_rel = (df_new - df_old) / df_old

    def style_diff(data: pd.DataFrame) -> pd.DataFrame:
        """
        Styler function that receives the diff_abs DataFrame (data)
        but uses the diff_rel DataFrame from the outer scope to determine colors.
        """
        # Create a DataFrame of empty strings with same shape as data
        styles = pd.DataFrame("", index=data.index, columns=data.columns)

        # Ensure diff_rel aligns with the subset currently being styled
        # (Though with axis=None, 'data' is the full dataframe)
        rel_aligned = diff_rel.loc[data.index, data.columns]

        # --- Define Styles (Matching Rich output) ---
        style_high_pos = (
            "background-color: #d9534f; color: white; font-weight: bold;"  # Strong Red
        )
        style_low_pos = "background-color: #ffcccb; color: black;"  # Salmon
        style_high_neg = (
            "background-color: #0275d8; color: white; font-weight: bold;"  # Strong Blue
        )
        style_low_neg = "background-color: #add8e6; color: black;"  # Light Blue
        style_dim = "color: #999999;"  # Dim/Grey

        # --- Apply Logic ---

        # 1. Dim (Small changes or NaNs in relative diff)
        # Note: We use .fillna(False) to handle NaNs in the boolean mask creation
        is_small_change = (rel_aligned.abs() < 0.05) | (data.abs() < 1e-6)
        mask_dim = is_small_change | rel_aligned.isna()
        styles[mask_dim] = style_dim

        # 2. Strong Positive (>= 20%)
        mask_high_pos = (rel_aligned >= 0.20) & ~mask_dim
        styles[mask_high_pos] = style_high_pos

        # 3. Low Positive (> 0 and < 20%)
        mask_low_pos = (rel_aligned > 0) & (rel_aligned < 0.20) & ~mask_dim
        styles[mask_low_pos] = style_low_pos

        # 4. Strong Negative (<= -20%)
        mask_high_neg = (rel_aligned <= -0.20) & ~mask_dim
        styles[mask_high_neg] = style_high_neg

        # 5. Low Negative (< 0 and > -20%)
        mask_low_neg = (rel_aligned < 0) & (rel_aligned > -0.20) & ~mask_dim
        styles[mask_low_neg] = style_low_neg

        return styles

    # Create the Styler object
    # We display diff_abs, but color it based on relative diff logic
    styler = (
        diff_abs.style.apply(style_diff, axis=None)
        .format("{:+.3g}", na_rep="-")
        .set_caption(title)
        .set_table_styles(
            [
                {
                    "selector": "caption",
                    "props": [("font-size", "1.5em"), ("font-weight", "bold")],
                },
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#f2f2f2"),
                        ("text-align", "center"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [("padding", "5px"), ("border", "1px solid #ddd")],
                },
            ]
        )
    )

    # Save to file
    with open(output_path, "w") as f:
        f.write(styler.to_html())


def pytest_generate_tests(metafunc: Metafunc) -> None:
    if "resource_dir" in metafunc.fixturenames:
        benchmark_cases = [
            d for d in (Path(__file__).parent / "resources").iterdir() if d.is_dir()
        ]
        metafunc.parametrize("resource_dir", benchmark_cases, ids=lambda p: p.stem)


@pytest.mark.slow
def test_all_ims_benchmark_edge_cases(resource_dir: Path) -> None:
    """Compare benchmark IM calculation against current implementation for each directory in resources for edge cases."""
    # Load the benchmark DataFrame
    benchmark_ffp = resource_dir / "im_benchmark.csv"
    data = pd.read_csv(benchmark_ffp, index_col=0)

    # Read the edge case waveform files
    comp_000_ffp = resource_dir / f"{resource_dir.stem}.000"
    comp_090_ffp = resource_dir / f"{resource_dir.stem}.090"
    comp_ver_ffp = resource_dir / f"{resource_dir.stem}.ver"

    # Read the files to a waveform array that's readable by IM Calculation
    dt, waveform = waveform_reading.read_ascii(comp_000_ffp, comp_090_ffp, comp_ver_ffp)

    im_list = [
        ims.IM.PGA,
        ims.IM.PGV,
        ims.IM.CAV,
        ims.IM.CAV5,
        ims.IM.Ds575,
        ims.IM.Ds595,
        ims.IM.AI,
        ims.IM.pSA,
    ]

    # Only some of the per-case benchmarks carry FAS columns; ask for FAS when
    # there is something to compare it against. (This used to key off record
    # length, back when a matrix had to exist on disk beforehand.)
    if data.columns.str.startswith("FAS").any():
        im_list.append(ims.IM.FAS)

    # Calculate the intensity measures
    result = im_calculation.calculate_ims(waveform, dt, ims_list=im_list)

    # Align columns and indices for comparison, dropping the components the
    # benchmark does not carry (the RotD orientations, which postdate it).
    components = [component for component in result.index if component in data.index]
    result = result.loc[components]
    expected = data.loc[components, result.columns]

    # Check for failure
    if any(
        not np.allclose(
            result.loc[rows, im].to_numpy(),
            expected.loc[rows, im].to_numpy(),
            atol=5e-4,
            rtol=0.01,
            equal_nan=True,
        )
        for im in result.columns
        for rows in [_benchmarked_components(im, components)]
    ):
        # Define output filename
        diff_filename = f"diff_fail_{resource_dir.stem}.html"
        diff_path = Path.cwd() / diff_filename  # Or use a specific artifacts dir

        print(f"\n[!] Benchmark mismatch. Saving HTML diff report to: {diff_path}")

        # Select only pSA columns as per original logic, or remove filter to show all
        save_diff_html(
            expected,
            result,
            output_path=diff_path,
            title=f"Differences for {resource_dir.stem}",
        )

    # Perform standard assertions
    for im in result.columns:
        rows = _benchmarked_components(im, components)
        assert result.loc[rows, im].values == pytest.approx(
            expected.loc[rows, im].values, abs=5e-4, rel=0.01, nan_ok=True
        ), f"Results for {im} do not match!\n{result}"


# Significant duration calculations are a combination of two
# independently tested rust functions, this integration test checks
# they are called correctly through the python interface


@pytest.mark.parametrize("percent_low,percent_high", [(5, 75), (5, 95), (20, 80)])
def test_significant_duration(
    sample_waveforms: npt.NDArray[np.float64],
    sample_time: npt.NDArray[np.float64],
    percent_low: float,
    percent_high: float,
) -> None:
    dt = 0.01
    result = ims.significant_duration(sample_waveforms, dt, percent_low, percent_high)

    assert result.attrs["name"] == "duration"
    assert set(result.data_vars) == set(ims.GEOM_COMPONENTS)
    for component in ims.GEOM_COMPONENTS:
        assert result[component].shape == (sample_waveforms.shape[1],)
        assert np.all(result[component].values >= 0)
        assert np.all(result[component].values <= len(sample_time) * dt)


@pytest.mark.parametrize(
    "percent_low,percent_high", [(95, 5), (5, 5), (-1, 95), (5, 101)]
)
def test_significant_duration_rejects_invalid_percent_bounds(
    sample_waveforms: npt.NDArray[np.float64],
    percent_low: float,
    percent_high: float,
) -> None:
    with pytest.raises(
        ValueError, match=r"^Need 0 <= percent_low < percent_high <= 100"
    ):
        ims.significant_duration(sample_waveforms, 0.01, percent_low, percent_high)


def test_ds5xx() -> None:
    comp_0 = np.ones((100,), dtype=np.float64)
    waveforms = np.zeros((3, 1, len(comp_0)), dtype=np.float64)
    waveforms[ims.Component.COMP_0, 0, :] = comp_0
    waveforms[ims.Component.COMP_90, 0, :] = comp_0 * 2
    waveforms[ims.Component.COMP_VER, 0, :] = comp_0 * 3
    dt = 1.0 / len(comp_0)

    ds575 = ims.ds575(waveforms, dt)
    ds595 = ims.ds595(waveforms, dt)
    assert ds575.attrs["name"] == "Ds575"
    assert ds595.attrs["name"] == "Ds595"
    assert ds575["000"].item() == pytest.approx(0.7)
    assert ds595["000"].item() == pytest.approx(0.9)


def test_nan_sample_propagates_to_every_dependent_im_component(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """A NaN sample in the 000 component must give NaN for every IM
    component that depends on it, rather than a finite but wrong value
    (issue #228). `sample_waveforms` has two identical stations, so station 1
    is an unaffected control."""
    waveforms = sample_waveforms.copy()
    waveforms[ims.Component.COMP_0, 0, 15] = np.nan
    dt = 0.01

    pga = ims.peak_ground_acceleration(waveforms)
    for component in [
        "000",
        "geom",
        "rotd0",
        "rotd50",
        "rotd100",
        "rotd0_orientation",
        "rotd100_orientation",
    ]:
        assert np.isnan(pga[component].values[0]), (
            f"PGA {component} should be NaN when 000 has a NaN sample"
        )
        assert np.isfinite(pga[component].values[1]), (
            f"PGA {component} should stay finite for the unaffected station"
        )
    for component in ["090", "ver"]:
        assert np.isfinite(pga[component].values[0]), (
            f"PGA {component} does not depend on 000 and should stay finite"
        )

    psa = ims.pseudo_spectral_acceleration(waveforms, [1.0], dt)
    for component in ims.ROTD_COMPONENTS:
        assert np.isnan(psa[component].values[0]).all(), (
            f"pSA {component} should be NaN when 000 has a NaN sample"
        )
        assert np.isfinite(psa[component].values[1]).all(), (
            f"pSA {component} should stay finite for the unaffected station"
        )

    ds595 = ims.ds595(waveforms, dt)
    for component in ["000", "geom"]:
        assert np.isnan(ds595[component].values[0]), (
            f"Ds595 {component} should be NaN when 000 has a NaN sample"
        )
    for component in ["090", "ver"]:
        assert np.isfinite(ds595[component].values[0]), (
            f"Ds595 {component} does not depend on 000 and should stay finite"
        )
    for component in ims.GEOM_COMPONENTS:
        assert np.isfinite(ds595[component].values[1]), (
            f"Ds595 {component} should stay finite for the unaffected station"
        )


# Contract guarantee on output shapes
@pytest.mark.parametrize(
    "func",
    [
        ims.peak_ground_acceleration,
        ims.peak_ground_velocity,
        ims.arias_intensity,
        ims.cumulative_absolute_velocity,
    ],
)
def test_peak_ground_parameters(
    sample_waveforms: npt.NDArray[np.float64],
    sample_time: npt.NDArray[np.float64],
    func: Callable,
) -> None:
    dt = float(sample_time[1] - sample_time[0])

    if func == ims.peak_ground_acceleration:
        result = func(sample_waveforms)
    else:
        result = func(sample_waveforms, dt)

    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) >= {"000", "090", "ver", "geom"}
    assert all((variable.values >= 0).all() for variable in result.data_vars.values())


# Test cases for Fourier Amplitude Spectra
@pytest.mark.parametrize("n_freqs", [1024, 2048])
def test_fourier_amplitude_spectra(
    sample_waveforms: npt.NDArray[np.float64],
    sample_time: npt.NDArray[np.float64],
    n_freqs: int,
) -> None:
    """Test Fourier Amplitude Spectra calculation."""
    dt = sample_time[1] - sample_time[0]
    freqs = np.logspace(-1, 1, n_freqs, dtype=np.float64)
    result = ims.fourier_amplitude_spectra(sample_waveforms, dt, freqs)

    # Check Dataset structure
    assert isinstance(result, xr.Dataset)
    assert result.attrs["name"] == "FAS"
    assert list(result.data_vars) == list(ims.FAS_COMPONENTS)
    assert np.allclose(result.coords["frequency"], freqs)
    assert all((variable.values >= 0).all() for variable in result.data_vars.values())


def test_nyquist_frequency() -> None:
    # Define test parameters
    n_stations = 2
    n_timesteps = 1024
    n_components = 3
    dt = 0.01  # Timestep resolution (s)
    nyquist_frequency = 1 / (2 * dt)

    # Generate test waveforms (random data for simplicity)
    waveforms = np.random.rand(n_components, n_stations, n_timesteps).astype(np.float64)

    # Define frequencies, including some above the Nyquist frequency
    freqs = np.array(
        [1.0, 10.0, 20.0, 60.0], dtype=np.float64
    )  # 60 Hz > Nyquist (50 Hz)
    with pytest.warns(RuntimeWarning):
        fas = ims.fourier_amplitude_spectra(waveforms, dt, freqs)

    # Verify that frequencies above Nyquist are filtered out
    expected_freqs = freqs[freqs <= nyquist_frequency]
    np.testing.assert_array_equal(fas.coords["frequency"].values, expected_freqs)

    # Verify the shape of the output
    assert len(fas.data_vars) == len(ims.FAS_COMPONENTS)
    for component in ims.FAS_COMPONENTS:
        assert fas[component].shape == (n_stations, len(expected_freqs)), (
            "Unexpected FAS shape."
        )


@pytest.mark.parametrize(
    "invalid_shape",
    [
        (100,),  # 1D array
        (2, 100),  # Missing component dimension
    ],
)
def test_invalid_waveform_shapes(invalid_shape: tuple[int, ...]) -> None:
    """Test handling of invalid waveform shapes."""
    waveforms = np.zeros(invalid_shape, dtype=np.float64)

    with pytest.raises(TypeError):
        ims.peak_ground_acceleration(waveforms)


@pytest.mark.parametrize("nt", [0, 1])
@pytest.mark.parametrize(
    "im_function",
    [
        ims.peak_ground_acceleration,
        functools.partial(ims.peak_ground_velocity, dt=0.01),
        functools.partial(ims.peak_ground_displacement, dt=0.01),
        functools.partial(ims.cumulative_absolute_velocity, dt=0.01),
        functools.partial(ims.arias_intensity, dt=0.01),
        functools.partial(ims.ds575, dt=0.01),
        functools.partial(ims.ds595, dt=0.01),
        functools.partial(
            ims.pseudo_spectral_acceleration, periods=np.array([1.0]), dt=0.01
        ),
        functools.partial(
            ims.fourier_amplitude_spectra, dt=0.01, freqs=np.array([1.0, 10.0])
        ),
    ],
)
def test_waveform_too_few_timesteps(im_function: Callable, nt: int) -> None:
    """Waveforms with fewer than 2 timesteps are rejected with a clear error
    (see issue #250) instead of failing cryptically or returning garbage."""
    waveforms = np.ones((3, 1, nt), dtype=np.float64) * 0.1

    with pytest.raises(ValueError, match="at least 2 timesteps"):
        im_function(waveforms)


@pytest.mark.parametrize("period", [0.0, -1.0, np.inf, np.nan])
def test_pseudo_spectral_acceleration_rejects_non_positive_periods(
    sample_waveforms: npt.NDArray[np.float64],
    period: float,
) -> None:
    """Periods must be strictly positive and finite (see issue #229): a
    period of zero corresponds to an infinite angular frequency, which
    silently produced NaN output rather than raising an error."""
    with pytest.raises(ValueError):
        ims.pseudo_spectral_acceleration(sample_waveforms, [period], 0.01)


@pytest.mark.slow
def test_fourier_amplitude_spectra_shape() -> None:
    n_stations, n_timesteps, n_components = 2, 1024, 3
    dt = 0.01
    waveforms = np.random.rand(n_components, n_stations, n_timesteps).astype(np.float64)
    freqs = np.array([1.0, 10.0, 20.0], dtype=np.float64)

    fas = ims.fourier_amplitude_spectra(waveforms, dt, freqs)
    assert len(fas.data_vars) == len(ims.FAS_COMPONENTS)
    for component in ims.FAS_COMPONENTS:
        assert fas[component].shape == (n_stations, len(freqs))


def test_fourier_amplitude_spectra_accepts_list() -> None:
    """Regression test: a plain list of frequencies raised AttributeError
    because `fourier_amplitude_spectra` called `.max()` on it."""
    waveforms = np.random.default_rng(0).normal(size=(3, 1, 1000))
    from_list = ims.fourier_amplitude_spectra(waveforms, 0.01, [1.0, 2.0])
    from_array = ims.fourier_amplitude_spectra(waveforms, 0.01, np.array([1.0, 2.0]))
    xr.testing.assert_equal(from_list, from_array)


@pytest.mark.parametrize("freq", [-1.0, np.nan, np.inf])
def test_fourier_amplitude_spectra_rejects_invalid_frequency(freq: float) -> None:
    """Negative or non-finite frequencies are rejected, as pSA rejects
    invalid periods."""
    waveforms = np.random.default_rng(0).normal(size=(3, 1, 1000))
    with pytest.raises(ValueError):
        ims.fourier_amplitude_spectra(waveforms, 0.01, [1.0, freq])


# Asserts that the RotDx values of PGA, PGV and pSA are invariant of the order of 000 and 090.
@given(
    waveform=nst.arrays(
        np.float64,
        shape=st.tuples(st.just(3), st.integers(2, 10), st.integers(10, 100)),
        elements=st.floats(0.01, 1, width=64).flatmap(
            lambda x: st.sampled_from([-1, 1]).flatmap(lambda sign: st.just(sign * x))
        ),
    ),
    im=st.sampled_from(
        [
            ims.peak_ground_acceleration,
            functools.partial(ims.peak_ground_velocity, dt=0.01),
            functools.partial(
                ims.pseudo_spectral_acceleration,
                periods=np.array([1.0]),
                dt=0.01,
            ),
        ]
    ),
)
@settings(deadline=None)
@pytest.mark.slow
def test_rotational_invariance(
    waveform: npt.NDArray[np.float64],
    im: Callable[[ims.Waveform], xr.Dataset],
) -> None:
    old_waveform = np.copy(waveform)
    waveform_ims = im(old_waveform)
    assert np.allclose(old_waveform, waveform)
    waveform_ims_transposed = im(waveform[[1, 0, 2]])
    assert isinstance(waveform_ims, xr.Dataset)
    assert isinstance(waveform_ims_transposed, xr.Dataset)
    for component in ["rotd0", "rotd50", "rotd100"]:
        value = waveform_ims[component].values.squeeze()
        value_t = waveform_ims_transposed[component].values.squeeze()
        assert value == pytest.approx(value_t)


# Asserts that 090, 000, and ver components are computed for the corresponding COMP_* enum values.
@given(
    waveform=nst.arrays(
        np.float64,
        shape=(3, 2, 10),  # (n_comp, n_stat, nt)
        elements=st.floats(0.1, 1),
    )
)
@settings(deadline=None)
def test_component_orientation(waveform: npt.NDArray[np.float64]) -> None:
    waveform_ims = ims.peak_ground_acceleration(waveform)

    assert_array_almost_equal(
        waveform_ims["000"].values,
        np.abs(waveform[ims.Component.COMP_0]).max(axis=1),
    )
    assert_array_almost_equal(
        waveform_ims["090"].values,
        np.abs(waveform[ims.Component.COMP_90]).max(axis=1),
    )
    assert_array_almost_equal(
        waveform_ims["ver"].values,
        np.abs(waveform[ims.Component.COMP_VER]).max(axis=1),
    )


def test_component_orientation_with_named_components(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """Component mapping is positional: index 0/1/2 -> 000/090/ver, regardless
    of how the input DataArray's `component` coordinate is labelled."""
    waveform = xr.DataArray(
        sample_waveforms,
        dims=("component", "station", "time"),
        coords={"component": ["x", "y", "z"]},
    )
    result = ims.peak_ground_acceleration(waveform)
    assert_array_almost_equal(
        result["000"].values, np.abs(sample_waveforms[0]).max(axis=-1)
    )
    assert_array_almost_equal(
        result["090"].values, np.abs(sample_waveforms[1]).max(axis=-1)
    )
    assert_array_almost_equal(
        result["ver"].values, np.abs(sample_waveforms[2]).max(axis=-1)
    )


# Lazy (dask-backed) input must produce a lazy Dataset whose computed values
# are bit-identical to the eager result -- station chunking never mixes rows,
# so nothing about laziness should change the numbers.
LAZY_CASES = [
    pytest.param(ims.peak_ground_acceleration, {}, id="pga"),
    pytest.param(ims.peak_ground_velocity, {"dt": 0.01}, id="pgv"),
    pytest.param(ims.peak_ground_displacement, {"dt": 0.01}, id="pgd"),
    pytest.param(ims.cumulative_absolute_velocity, {"dt": 0.01}, id="cav"),
    pytest.param(
        ims.cumulative_absolute_velocity, {"dt": 0.01, "threshold": 5}, id="cav5"
    ),
    pytest.param(ims.arias_intensity, {"dt": 0.01}, id="ai"),
    pytest.param(ims.ds575, {"dt": 0.01}, id="ds575"),
]


@pytest.mark.parametrize("func,kwargs", LAZY_CASES)
def test_lazy_matches_eager(
    sample_waveforms: npt.NDArray[np.float64],
    func: Callable[..., xr.Dataset],
    kwargs: dict,
) -> None:
    lazy_input = _to_dask(sample_waveforms, station_chunk=1)
    eager = func(sample_waveforms, **kwargs)
    lazy = func(lazy_input, **kwargs)

    assert all(v.chunks is not None for v in lazy.data_vars.values())
    assert "units" not in lazy.attrs  # keep_attrs=False: input attrs must not leak

    computed = lazy.compute()
    for component in eager.data_vars:
        assert_array_equal(eager[component].values, computed[component].values)


def test_lazy_matches_eager_psa(sample_waveforms: npt.NDArray[np.float64]) -> None:
    periods = np.array([0.1, 0.5, 1.0])
    lazy_input = _to_dask(sample_waveforms, station_chunk=1)
    eager = ims.pseudo_spectral_acceleration(sample_waveforms, periods, 0.01)
    lazy = ims.pseudo_spectral_acceleration(lazy_input, periods, 0.01)

    assert all(v.chunks is not None for v in lazy.data_vars.values())
    computed = lazy.compute()
    for component in eager.data_vars:
        assert_array_equal(eager[component].values, computed[component].values)


def test_rotd_orientations_match_a_direct_angle_sweep(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """Each orientation must name the angle its statistic came from, and
    RotD50 must be the median, against a plain numpy sweep of the two
    horizontal components."""
    result = ims.peak_ground_acceleration(sample_waveforms)
    comp_0 = sample_waveforms[ims.Component.COMP_0]
    comp_90 = sample_waveforms[ims.Component.COMP_90]

    angles = np.deg2rad(np.arange(180))
    # (n_stations, 180): the peak rotated amplitude at every integer angle.
    sweep = np.abs(
        np.cos(angles)[np.newaxis, :, np.newaxis] * comp_0[:, np.newaxis, :]
        + np.sin(angles)[np.newaxis, :, np.newaxis] * comp_90[:, np.newaxis, :]
    ).max(axis=-1)

    assert_array_equal(sweep.argmin(axis=-1), result["rotd0_orientation"].values)
    assert_array_equal(sweep.argmax(axis=-1), result["rotd100_orientation"].values)
    assert_array_equal(sweep.min(axis=-1), result["rotd0"].values)
    assert_array_equal(sweep.max(axis=-1), result["rotd100"].values)

    sorted_sweep = np.sort(sweep, axis=-1)
    assert_array_equal(
        (sorted_sweep[..., 89] + sorted_sweep[..., 90]) / 2, result["rotd50"].values
    )


@pytest.mark.parametrize("polarisation", [0, 30, 45, 100, 179])
def test_rotd_orientation_of_a_polarised_record(polarisation: int) -> None:
    """A linearly polarised record fixes the orientations exactly: it peaks
    along its own direction and vanishes across it, which pins the angle
    convention (degrees, anticlockwise from the 000 component)."""
    time = np.arange(0, 1, 0.005)
    motion = np.sin(2 * np.pi * 5 * time) * np.exp(-2 * time)
    direction = np.deg2rad(polarisation)
    waveform = np.stack(
        [
            (motion * np.cos(direction))[np.newaxis],
            (motion * np.sin(direction))[np.newaxis],
            np.zeros((1, len(time))),
        ]
    )

    result = ims.peak_ground_acceleration(waveform)
    assert result["rotd100_orientation"].values == pytest.approx(polarisation)
    assert result["rotd0_orientation"].values == pytest.approx(
        (polarisation + 90) % 180
    )
    # Across the direction of motion there is nothing to see, and the sqrt(2)
    # bound on RotD100 / RotD50 is attained.
    assert result["rotd0"].values == pytest.approx(0, abs=1e-12)
    assert result["rotd100"].values / result["rotd50"].values == pytest.approx(
        np.sqrt(2), rel=1e-9
    )


def test_fas_matches_smoothing_every_bin_then_interpolating(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """FAS applies smoothing and interpolation as one matrix. That must give
    what smoothing every rfft bin and then interpolating gives, including at
    0 Hz, on a bin, between bins and at the Nyquist frequency."""
    dt = 0.01
    n_fft = 128
    bin_frequencies = np.fft.rfftfreq(n_fft, dt)
    freqs = np.array([0.0, 0.5, bin_frequencies[7], 3.3, 12.0, 49.99, 50.0])
    rng = np.random.default_rng(0)
    waveforms = sample_waveforms + rng.standard_normal(sample_waveforms.shape)

    spectra = np.abs(np.fft.rfft(waveforms, n=n_fft, axis=-1) * dt)
    eas = np.sqrt(0.5 * (spectra[0] ** 2 + spectra[1] ** 2))
    n_bins = len(bin_frequencies)
    every_bin = konno_ohmachi.interpolated_smoothing_matrix(n_bins, np.arange(n_bins))
    smoothed = np.concatenate([spectra, eas[np.newaxis]]) @ every_bin.T
    expected = np.apply_along_axis(
        lambda row: np.interp(freqs, bin_frequencies, row), -1, smoothed
    )

    fas = ims.fourier_amplitude_spectra(waveforms, dt, freqs)

    for index, component in enumerate(["000", "090", "ver", "eas"]):
        assert fas[component].values == pytest.approx(expected[index], rel=1e-12)
    assert fas["geom"].values == pytest.approx(
        np.sqrt(expected[0] * expected[1]), rel=1e-12
    )


@pytest.fixture
def polarised_waveforms() -> npt.NDArray[np.float64]:
    """Two stations of noise whose horizontals differ in strength and are
    partly correlated, so that the FAS depends on orientation."""
    rng = np.random.default_rng(1)
    waveforms = rng.standard_normal((3, 2, 300))
    waveforms[1] = 0.4 * waveforms[1] + 0.5 * waveforms[0]
    return waveforms


FAS_ROTD_FREQUENCIES = np.array([0.0, 0.7, 3.0, 11.0, 25.0, 50.0])


def test_fas_rotd_matches_rotating_the_waveform(
    polarised_waveforms: npt.NDArray[np.float64],
) -> None:
    """The RotD components are taken over spectra rotated in the frequency
    domain. Rotating the record itself and taking the FAS of the result at
    every angle must give the same statistics and orientations."""
    dt = 0.01
    comp_0, comp_90, comp_ver = polarised_waveforms
    sweep = []
    for angle in np.radians(np.arange(180)):
        rotated = np.stack(
            [np.cos(angle) * comp_0 + np.sin(angle) * comp_90, comp_90, comp_ver]
        )
        fas = ims.fourier_amplitude_spectra(rotated, dt, FAS_ROTD_FREQUENCIES)
        sweep.append(fas["000"].values)
    sweep = np.array(sweep)

    fas = ims.fourier_amplitude_spectra(polarised_waveforms, dt, FAS_ROTD_FREQUENCIES)

    assert fas["rotd0"].values == pytest.approx(sweep.min(axis=0), rel=1e-9)
    assert fas["rotd50"].values == pytest.approx(np.median(sweep, axis=0), rel=1e-9)
    assert fas["rotd100"].values == pytest.approx(sweep.max(axis=0), rel=1e-9)
    assert_array_equal(fas["rotd0_orientation"].values, sweep.argmin(axis=0))
    assert_array_equal(fas["rotd100_orientation"].values, sweep.argmax(axis=0))


def test_fas_rotd_brackets_the_components(
    polarised_waveforms: npt.NDArray[np.float64],
) -> None:
    """0 and 90 degrees are two of the angles swept, and RotD50 cannot exceed
    EAS: the squared smoothed spectra of a perpendicular pair sum to at most
    twice the squared smoothed EAS."""
    fas = ims.fourier_amplitude_spectra(polarised_waveforms, 0.01, FAS_ROTD_FREQUENCIES)

    for component in ["000", "090"]:
        assert np.all(fas["rotd0"] <= fas[component] * (1 + 1e-12))
        assert np.all(fas[component] <= fas["rotd100"] * (1 + 1e-12))
    assert np.all(fas["rotd0"] <= fas["rotd50"])
    assert np.all(fas["rotd50"] <= fas["rotd100"])
    assert np.all(fas["rotd50"] <= fas["eas"] * (1 + 1e-12))
    assert np.all(fas["rotd100"] <= np.sqrt(2) * fas["eas"] * (1 + 1e-12))
    # The fixture is polarised, so the bounds above are not met trivially.
    assert np.all(
        fas["rotd100"].sel(frequency=3.0) > 1.05 * fas["rotd0"].sel(frequency=3.0)
    )


@pytest.mark.parametrize("degrees", [17.0, 45.0, 200.0])
def test_fas_eas_does_not_depend_on_orientation(
    polarised_waveforms: npt.NDArray[np.float64], degrees: float
) -> None:
    """Rotating the horizontal axes is a unitary map of the two spectra, so it
    preserves the power EAS is built from at every frequency."""
    comp_0, comp_90, comp_ver = polarised_waveforms
    angle = np.radians(degrees)
    turned = np.stack(
        [
            np.cos(angle) * comp_0 + np.sin(angle) * comp_90,
            -np.sin(angle) * comp_0 + np.cos(angle) * comp_90,
            comp_ver,
        ]
    )

    fas = ims.fourier_amplitude_spectra(polarised_waveforms, 0.01, FAS_ROTD_FREQUENCIES)
    fas_turned = ims.fourier_amplitude_spectra(turned, 0.01, FAS_ROTD_FREQUENCIES)

    assert fas_turned["eas"].values == pytest.approx(fas["eas"].values, rel=1e-12)
    assert not np.allclose(fas_turned["geom"].values, fas["geom"].values, rtol=1e-3)


def test_fas_rotd_orientation_follows_a_rotation_of_the_axes(
    polarised_waveforms: npt.NDArray[np.float64],
) -> None:
    """Turning the axes by a whole number of degrees maps the swept angles
    onto themselves, so the RotD values stay put and their orientations
    shift by that many degrees."""
    comp_0, comp_90, comp_ver = polarised_waveforms
    angle = np.radians(25)
    turned = np.stack(
        [
            np.cos(angle) * comp_0 + np.sin(angle) * comp_90,
            -np.sin(angle) * comp_0 + np.cos(angle) * comp_90,
            comp_ver,
        ]
    )
    freqs = FAS_ROTD_FREQUENCIES[1:]

    fas = ims.fourier_amplitude_spectra(polarised_waveforms, 0.01, freqs)
    fas_turned = ims.fourier_amplitude_spectra(turned, 0.01, freqs)

    for component in ["rotd0", "rotd50", "rotd100"]:
        assert fas_turned[component].values == pytest.approx(
            fas[component].values, rel=1e-9
        )
    for component in ["rotd0_orientation", "rotd100_orientation"]:
        assert_array_equal(
            fas_turned[component].values, (fas[component].values - 25) % 180
        )


def test_fas_rotd_of_a_linearly_polarised_record() -> None:
    """A record that moves along one line has no motion across it: RotD100 is
    the FAS along the line, at the line's angle, and RotD0 vanishes at right
    angles to it."""
    rng = np.random.default_rng(2)
    motion = rng.standard_normal(256)
    angle = np.radians(30)
    waveforms = np.stack(
        [np.cos(angle) * motion, np.sin(angle) * motion, np.zeros_like(motion)]
    )[:, np.newaxis, :]
    freqs = np.array([1.0, 5.0, 20.0])

    fas = ims.fourier_amplitude_spectra(waveforms, 0.01, freqs)
    along = ims.fourier_amplitude_spectra(
        np.stack([motion, motion, motion])[:, np.newaxis, :], 0.01, freqs
    )["000"]

    assert fas["rotd100"].values == pytest.approx(along.values, rel=1e-12)
    assert_array_equal(fas["rotd100_orientation"].values, 30)
    assert_array_equal(fas["rotd0_orientation"].values, 120)
    assert np.all(fas["rotd0"].values < 1e-12 * fas["rotd100"].values)
    assert fas["eas"].values == pytest.approx(along.values / np.sqrt(2), rel=1e-12)


def test_fas_rotd_is_nan_for_a_non_finite_record(
    polarised_waveforms: npt.NDArray[np.float64],
) -> None:
    """A NaN sample has no spectrum, so its station has no RotD statistics or
    orientations, while the other station is unaffected."""
    broken = polarised_waveforms.copy()
    broken[0, 0, 10] = np.nan

    fas = ims.fourier_amplitude_spectra(broken, 0.01, FAS_ROTD_FREQUENCIES)
    intact = ims.fourier_amplitude_spectra(
        polarised_waveforms, 0.01, FAS_ROTD_FREQUENCIES
    )

    for component in ims.ROTD_COMPONENTS[4:]:
        assert np.all(np.isnan(fas[component].isel(station=0).values))
        assert_array_equal(
            fas[component].isel(station=1).values,
            intact[component].isel(station=1).values,
        )


def test_fas_rotd_does_not_depend_on_the_angle_block_size(
    polarised_waveforms: npt.NDArray[np.float64], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Long records are rotated a few angles at a time to bound memory."""
    whole = ims.fourier_amplitude_spectra(
        polarised_waveforms, 0.01, FAS_ROTD_FREQUENCIES
    )
    # 257 bins of complex128: seven angles to a block, which does not divide 180.
    monkeypatch.setattr(ims, "ROTD_BLOCK_BYTES", 7 * 257 * 16)
    blocked = ims.fourier_amplitude_spectra(
        polarised_waveforms, 0.01, FAS_ROTD_FREQUENCIES
    )

    for component in ims.FAS_COMPONENTS:
        assert blocked[component].values == pytest.approx(
            whole[component].values, rel=1e-12
        )


def test_lazy_matches_eager_fas(sample_waveforms: npt.NDArray[np.float64]) -> None:
    freqs = np.logspace(-1, 1, 16, dtype=np.float64)
    lazy_input = _to_dask(sample_waveforms, station_chunk=1)
    eager = ims.fourier_amplitude_spectra(sample_waveforms, 0.01, freqs)
    lazy = ims.fourier_amplitude_spectra(lazy_input, 0.01, freqs)

    assert all(v.chunks is not None for v in lazy.data_vars.values())
    computed = lazy.compute()
    # BLAS may re-block the Konno matmul differently per station chunk, so
    # allow a little slack rather than requiring bit-identical results.
    for component in eager.data_vars:
        assert_array_almost_equal(
            eager[component].values, computed[component].values, decimal=10
        )


def test_lazy_preserves_station_coord_and_extra_coords(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    n_stations = sample_waveforms.shape[1]
    waveform = xr.DataArray(
        da.from_array(sample_waveforms, chunks=(3, 1, sample_waveforms.shape[2])),
        dims=("component", "station", "time"),
        coords={
            "station": [f"stat_{i}" for i in range(n_stations)],
            "latitude": ("station", np.arange(n_stations, dtype=np.float64)),
            "longitude": ("station", -np.arange(n_stations, dtype=np.float64)),
        },
    )
    result = ims.peak_ground_acceleration(waveform)
    assert_array_equal(result.station.values, waveform.station.values)
    assert_array_equal(result.latitude.values, waveform.latitude.values)
    assert_array_equal(result.longitude.values, waveform.longitude.values)


def test_rechunks_component_and_time_core_dims(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """A waveform chunked across `component`/`time` (as a real broadband file
    opened with `chunks={}` might be) must still work: `_as_waveform` forces
    those two dims back to a single chunk before `apply_ufunc` sees them."""
    waveform = xr.DataArray(
        da.from_array(sample_waveforms, chunks=(1, 1, 5)),
        dims=("component", "station", "time"),
    )
    result = ims.peak_ground_acceleration(waveform)
    computed = result.compute()
    expected = ims.peak_ground_acceleration(sample_waveforms)
    for component in expected.data_vars:
        assert_array_equal(expected[component].values, computed[component].values)


@pytest.mark.parametrize("dt", [0.0005, 0.005, 0.02])
def test_nigam_jennings_coefficients_match_scipy_foh(dt: float) -> None:
    periods = np.array([0.01, 0.05, 0.1, 0.5, 1.0, 10.0])
    coefficients = ims._nigam_jennings_coefficients(periods, dt, 0.05)
    for period, row in zip(periods, coefficients):
        w = 2 * np.pi / period
        state = np.array([[0, 1], [-(w**2), -2 * 0.05 * w]])
        # Outputs [u, v] and load -a_g, so the feedthrough is the a_g[n+1] term.
        a, b, _, d, _ = sp.signal.cont2discrete(
            (state, np.array([[0.0], [-1.0]]), np.eye(2), np.zeros((2, 1))),
            dt,
            method="foh",
        )
        b_n = b[:, 0] - a @ d[:, 0]
        # Rescale the state [u, v] to [w^2 u, v].
        scale = np.array([w**2, 1.0])
        a = a * scale[:, np.newaxis] / scale
        expected = np.concatenate([a.ravel(), b_n * scale, d[:, 0] * scale])
        np.testing.assert_allclose(row, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "period,factor", [(1.0, 1), (0.05, 1), (0.049, 2), (0.025, 2), (0.02, 4), (0.01, 8)]
)
def test_upsampling_factors(period: float, factor: int) -> None:
    assert ims._upsampling_factors(np.array([period]), 0.005)[0] == factor


def test_sinc_upsample_interpolates_band_limited_signals() -> None:
    dt = 0.01
    t = np.arange(1000) * dt
    # A pulse well below Nyquist, decayed to zero at both ends of the record.
    envelope = np.exp(-(((t - 5) / 1.0) ** 2))
    signal = envelope * np.sin(2 * np.pi * 7.3 * t)
    upsampled = ims._upsample_record(signal[np.newaxis], 8)[0]

    assert upsampled.shape == ((len(t) - 1) * 8 + 1,)
    np.testing.assert_allclose(upsampled[::8], signal, atol=1e-12)
    fine_t = np.arange(len(upsampled)) * dt / 8
    expected = np.exp(-(((fine_t - 5) / 1.0) ** 2)) * np.sin(2 * np.pi * 7.3 * fine_t)
    np.testing.assert_allclose(upsampled, expected, atol=1e-8)


def test_psa_matches_an_independent_oscillator_solution() -> None:
    """pSA at periods solved without upsampling must equal the peak response of
    scipy's own linear-interpolation simulation of the oscillator."""
    dt = 0.005
    rng = np.random.default_rng(0)
    t = np.arange(4000) * dt
    ag = rng.normal(size=t.size) * np.sin(np.pi * t / t[-1]) ** 2
    waveforms = np.broadcast_to(ag, (3, 1, t.size))
    periods = np.array([0.05, 0.1, 0.3, 1.0, 3.0])

    result = ims.pseudo_spectral_acceleration(waveforms, periods, dt)

    for period, value in zip(periods, result["000"].values[0]):
        w = 2 * np.pi / period
        system = (
            np.array([[0.0, 1.0], [-(w**2), -2 * ims.DAMPING * w]]),
            np.array([[0.0], [-1.0]]),
            np.array([[1.0, 0.0]]),
            np.array([[0.0]]),
        )
        _, u, _ = sp.signal.lsim(system, ag, t, interp=True)
        assert value == pytest.approx(w**2 * np.abs(u).max(), rel=1e-8)


def test_short_period_psa_tends_to_pga() -> None:
    """A stiff oscillator moves with the ground, so pSA must approach the peak
    of the continuous acceleration, including any peak between samples."""
    dt = 0.02

    def acceleration(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        envelope = np.exp(-(((t - 10) / 3) ** 2))
        return envelope * (
            np.sin(2 * np.pi * 1.1 * t) + 0.5 * np.sin(2 * np.pi * 2.3 * t)
        )

    ag = acceleration(np.arange(1000, dtype=np.float64) * dt)
    waveforms = np.broadcast_to(ag, (3, 1, ag.size))
    peak = np.abs(acceleration(np.arange(1000 * 64, dtype=np.float64) * dt / 64)).max()

    psa = ims.pseudo_spectral_acceleration(waveforms, np.array([0.01]), dt)
    assert psa["000"].item() == pytest.approx(peak, rel=1e-3)


def test_upsampled_psa_is_nan_only_for_the_non_finite_station(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    waveforms = sample_waveforms.copy()
    waveforms[ims.Component.COMP_0, 0, 10] = np.nan
    psa = ims.pseudo_spectral_acceleration(waveforms, [0.02, 1.0], 0.01)
    for component in ims.ROTD_COMPONENTS:
        assert np.isnan(psa[component].values[0]).all()
        assert np.isfinite(psa[component].values[1]).all()


@pytest.mark.parametrize("bandwidth", [0.0, -40.0, np.nan])
def test_fourier_amplitude_spectra_invalid_bandwidth(bandwidth: float) -> None:
    """An invalid Konno-Ohmachi bandwidth raises a clear error, not a NaN failure."""
    waveform = np.random.default_rng(0).normal(size=(3, 1, 1000))
    with pytest.raises(ValueError, match="bandwidth must be positive and finite"):
        ims.fourier_amplitude_spectra(
            waveform, 0.01, np.array([1.0, 5.0, 10.0]), bandwidth=bandwidth
        )


def test_psa_scalar_period_matches_length_one_list(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """A scalar period gives the same result as a one-element list."""
    scalar = ims.pseudo_spectral_acceleration(sample_waveforms, 0.5, 0.01)
    listed = ims.pseudo_spectral_acceleration(sample_waveforms, [0.5], 0.01)
    xr.testing.assert_identical(scalar, listed)
    assert scalar.sizes["period"] == 1


def test_fas_scalar_frequency_matches_length_one_list(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """A scalar frequency gives the same result as a one-element list."""
    scalar = ims.fourier_amplitude_spectra(sample_waveforms, 0.01, 1.0)
    listed = ims.fourier_amplitude_spectra(sample_waveforms, 0.01, [1.0])
    xr.testing.assert_identical(scalar, listed)
    assert scalar.sizes["frequency"] == 1


def test_fas_empty_frequencies_returns_empty_frequency_dimension(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """Empty freqs returns an empty frequency dimension, like pSA with no periods."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fas = ims.fourier_amplitude_spectra(sample_waveforms, 0.01, [])
    assert fas.sizes["frequency"] == 0
    for component in ims.FAS_COMPONENTS:
        assert fas[component].shape == (sample_waveforms.shape[1], 0)


@pytest.mark.parametrize(
    "pgv,expected_mmi",
    [
        (1.0, 3.78),  # log10 = 0: low segment intercept
        (10.0, 2.89 + 3.16),  # log10 = 1: high segment
        (100.0, 2.89 + 3.16 * 2),
        (0.1, 3.78 - 1.47),
        (0.0, 1.0),  # log10 = -inf clips to MMI 1
        (1e6, 10.0),  # clips to MMI 10
    ],
)
def test_worden_mmi_values(pgv: float, expected_mmi: float) -> None:
    mmi = ims.worden_mmi(xr.DataArray([pgv], dims="station"))
    assert mmi.values[0] == pytest.approx(expected_mmi)


def test_worden_mmi_is_continuous_at_break() -> None:
    """The low and high segments meet (to coefficient rounding) at log10(PGV) = 0.53."""
    t1 = 0.53
    pgv = xr.DataArray(10 ** np.array([t1 - 1e-9, t1 + 1e-9]), dims="station")
    below, above = ims.worden_mmi(pgv).values
    assert below == pytest.approx(above, abs=0.01)


def test_worden_mmi_is_monotonic_and_propagates_nan() -> None:
    pgv = xr.DataArray(np.logspace(-3, 4, 200), dims="station")
    assert np.all(np.diff(ims.worden_mmi(pgv).values) >= 0)
    assert np.isnan(ims.worden_mmi(xr.DataArray([np.nan], dims="station")).values[0])


def test_worden_mmi_lazy_matches_eager(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """Dask-backed PGV gives a lazy MMI with the input's chunks, dims and
    coords, and the same values as the eager computation."""
    n_stations = sample_waveforms.shape[1]
    coords = {
        "station": [f"stat_{i}" for i in range(n_stations)],
        "latitude": ("station", np.arange(n_stations, dtype=np.float64)),
    }
    eager_pgv = (
        ims.peak_ground_velocity(sample_waveforms, 0.01)
        .drop_vars(["rotd0_orientation", "rotd100_orientation"])
        .to_dataarray("component")
        .assign_coords(coords)
    )
    lazy_pgv = eager_pgv.chunk({"station": 1})

    lazy = ims.worden_mmi(lazy_pgv)
    assert lazy.chunks == lazy_pgv.chunks
    assert lazy.dims == eager_pgv.dims
    assert lazy.name == "MMI"
    assert_array_equal(lazy.station.values, eager_pgv.station.values)
    assert_array_equal(lazy.latitude.values, eager_pgv.latitude.values)
    assert_array_equal(lazy.compute().values, ims.worden_mmi(eager_pgv).values)


def test_worden_mmi_from_pgv_dataset(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    """Each PGV component maps to its own MMI; orientations are dropped."""
    pgv = ims.peak_ground_velocity(sample_waveforms, 0.01)
    mmi = ims.worden_mmi_from_pgv(pgv)
    assert mmi.attrs["name"] == ims.IM.MMI
    assert set(mmi.data_vars) == set(ims.ROTD_COMPONENTS) - {
        "rotd0_orientation",
        "rotd100_orientation",
    }
    for component in mmi.data_vars:
        assert_array_equal(mmi[component].values, ims.worden_mmi(pgv[component]).values)


def test_worden_mmi_from_pgv_dataset_is_lazy(
    sample_waveforms: npt.NDArray[np.float64],
) -> None:
    lazy_pgv = ims.peak_ground_velocity(
        _to_dask(sample_waveforms, station_chunk=1), 0.01
    )
    lazy = ims.worden_mmi_from_pgv(lazy_pgv)
    assert all(v.chunks is not None for v in lazy.data_vars.values())
    xr.testing.assert_identical(
        lazy.compute(), ims.worden_mmi_from_pgv(lazy_pgv.compute())
    )


def test_calculate_ims_mmi_matches_pgv_conversion() -> None:
    waveform = np.random.default_rng(0).normal(scale=0.1, size=(1000, 3))
    result = im_calculation.calculate_ims(
        waveform, 0.01, ims_list=[ims.IM.PGV, ims.IM.MMI]
    )
    # MMI has no RotD orientation rows, so those are NaN in the frame.
    rows = [row for row in result.index if not row.endswith("_orientation")]
    expected = ims.worden_mmi(xr.DataArray(result.loc[rows, "PGV"].to_numpy()))
    assert_array_equal(result.loc[rows, "MMI"].to_numpy(), expected.values)
    assert result.loc[result.index.difference(rows), "MMI"].isna().all()


def test_fas_kernel_bounds_concurrent_blas_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """More threads than OpenBLAS can serve share it without changing the FAS."""
    callers, workers = 2, 8
    monkeypatch.setattr(ims, "_BLAS_CALLERS", threading.BoundedSemaphore(callers))
    lock = threading.Lock()
    running = peak = 0

    class SlowTranspose:
        """Right operand of `spectra @ smoothing.T` that counts its callers."""

        __array_ufunc__ = None

        def __init__(self, matrix: np.ndarray) -> None:
            self.matrix = matrix

        def __rmatmul__(self, spectra: np.ndarray) -> np.ndarray:
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.02)
            with lock:
                running -= 1
            return spectra @ self.matrix.T

    class Smoothing:
        def __init__(self, matrix: np.ndarray) -> None:
            self.shape = matrix.shape
            self.T = SlowTranspose(matrix)

    n_fft = 64
    matrix = konno_ohmachi.interpolated_smoothing_matrix(
        n_fft // 2 + 1, np.linspace(1, n_fft // 2, 5)
    )
    block = np.random.default_rng(0).standard_normal((1, 3, 50))
    kernel = functools.partial(ims._fas_kernel, block, dt=0.01, n_fft=n_fft)
    with ThreadPoolExecutor(workers) as executor:
        futures = [
            executor.submit(
                kernel,
                smoothing=Smoothing(matrix),  # ty: ignore[invalid-argument-type]
            )
            for _ in range(workers)
        ]
        results = [future.result() for future in futures]

    assert peak == callers
    expected = kernel(smoothing=matrix)
    for result in results:
        assert_array_equal(result, expected)
