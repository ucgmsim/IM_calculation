pub mod arias_intensity;
pub mod cav;
pub mod constants;
pub mod konno_ohmachi;
pub mod psa;
pub mod rotd;
pub mod significant_duration;
mod trapz;
use pyo3::prelude::*;

/// A Python module implemented in Rust. The name of this function must match
/// the `lib.name` setting in the `Cargo.toml`, else Python will not be able to
/// import the module.
#[pymodule]
mod _core {
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
    use pyo3::prelude::*;

    use crate::arias_intensity;
    use crate::cav;
    use crate::konno_ohmachi;
    use crate::psa;
    use crate::rotd;
    use crate::significant_duration;

    #[pyfunction]
    fn _arias_intensity<'py>(
        py: Python<'py>,
        waveforms_py: PyReadonlyArray2<f64>,
        dt: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let waveforms = waveforms_py.as_array();
        let waveform_ai = py.detach(|| arias_intensity::arias_intensity(waveforms, dt));
        waveform_ai.into_pyarray(py)
    }

    #[pyfunction]
    fn _cav<'py>(
        py: Python<'py>,
        waveforms_py: PyReadonlyArray2<f64>,
        dt: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let waveforms = waveforms_py.as_array();
        let waveform_cav = py.detach(|| cav::cav(waveforms, dt));
        waveform_cav.into_pyarray(py)
    }

    /// Rows `start..stop` of the Konno-Ohmachi smoothing matrix.
    ///
    /// Returns a `(stop - start, n_bins)` row-major `float32` array. Row `c` is
    /// the set of weights that produce output bin `c` and sums to one.
    #[pyfunction]
    fn _konno_ohmachi_matrix_rows<'py>(
        py: Python<'py>,
        n_bins: usize,
        bandwidth: f64,
        start: usize,
        stop: usize,
    ) -> Bound<'py, PyArray2<f32>> {
        let rows = py.detach(|| konno_ohmachi::matrix_rows(n_bins, bandwidth, start, stop));
        rows.into_pyarray(py)
    }

    /// Rows of the Konno-Ohmachi smoothing matrix linearly interpolated at
    /// fractional bin `positions`.
    ///
    /// Returns a `(len(positions), n_bins)` row-major `float64` array whose rows
    /// each sum to one. Every position must lie in `0..=n_bins - 1`.
    #[pyfunction]
    fn _konno_ohmachi_interpolated_rows<'py>(
        py: Python<'py>,
        n_bins: usize,
        bandwidth: f64,
        positions_py: PyReadonlyArray1<f64>,
    ) -> Bound<'py, PyArray2<f64>> {
        let positions = positions_py.as_array();
        let rows = py.detach(|| konno_ohmachi::interpolated_rows(n_bins, bandwidth, positions));
        rows.into_pyarray(py)
    }

    /// Konno-Ohmachi smoothing of `(n_spectra, n_bins)` spectra, matrix-free.
    #[pyfunction]
    fn _konno_ohmachi_smooth<'py>(
        py: Python<'py>,
        spectra_py: PyReadonlyArray2<f64>,
        bandwidth: f64,
    ) -> Bound<'py, PyArray2<f64>> {
        let spectra = spectra_py.as_array();
        let smoothed = py.detach(|| konno_ohmachi::smooth(spectra, bandwidth));
        smoothed.into_pyarray(py)
    }

    /// Pseudo-spectral acceleration statistics for every station and period.
    ///
    /// The three components have shape `(ns, nt)` and `coefficients` has
    /// shape `(n_periods, 8)`, one oscillator per row as documented on
    /// [`psa::N_COEFFICIENTS`]. Returns an `(ns, n_periods, 9)` array whose last axis is laid out as
    /// `ROTD_COMPONENTS`: the 000, 090, vertical and geometric mean peaks,
    /// then the five columns [`_rotd`] returns.
    #[pyfunction]
    fn _psa<'py>(
        py: Python<'py>,
        comp_0_py: PyReadonlyArray2<f64>,
        comp_90_py: PyReadonlyArray2<f64>,
        comp_ver_py: PyReadonlyArray2<f64>,
        coefficients_py: PyReadonlyArray2<f64>,
    ) -> Bound<'py, PyArray3<f64>> {
        let comp_0 = comp_0_py.as_array();
        let comp_90 = comp_90_py.as_array();
        let comp_ver = comp_ver_py.as_array();
        let coefficients = coefficients_py.as_array();
        let psa = py.detach(|| psa::psa(&comp_0, &comp_90, &comp_ver, &coefficients));
        psa.into_pyarray(py)
    }

    /// RotD statistics of every `(comp_0, comp_90)` pair.
    ///
    /// Returns an `(ns, 5)` array: RotD00, RotD50 and RotD100, then the
    /// orientation in degrees at which RotD00 and RotD100 occur.
    #[pyfunction]
    fn _rotd<'py>(
        py: Python<'py>,
        comp_0_py: PyReadonlyArray2<f64>,
        comp_90_py: PyReadonlyArray2<f64>,
    ) -> Bound<'py, PyArray2<f64>> {
        let comp_0 = comp_0_py.as_array();
        let comp_90 = comp_90_py.as_array();
        let rotd_stats = py.detach(|| rotd::rotd(comp_0, comp_90));
        rotd_stats.into_pyarray(py)
    }

    #[pyfunction]
    fn _significant_duration<'py>(
        py: Python<'py>,
        waveforms_py: PyReadonlyArray2<f64>,
        dt: f64,
        low: f64,
        high: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let waveforms = waveforms_py.as_array();
        let ds = py.detach(|| {
            let arias_intensity = arias_intensity::cumulative_arias_intensity(waveforms, dt);
            significant_duration::significant_duration(arias_intensity.view(), dt, low, high)
        });
        ds.into_pyarray(py)
    }
}
