//! Python bindings for Taguchi.
//!
//! This module exposes the core functionality of the library to Python
//! using `PyO3`. Enable the `python` feature to use this.

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::OABuilder;
use crate::oa::OA;

/// Python wrapper for `OAParams`
#[pyclass(name = "OAParams")]
#[derive(Clone)]
pub struct PyOAParams {
    /// Number of runs
    #[pyo3(get)]
    pub runs: usize,
    /// Number of factors
    #[pyo3(get)]
    pub factors: usize,
    /// Strength of the array
    #[pyo3(get)]
    pub strength: u32,
}

/// Python wrapper for OA
#[pyclass(name = "OA")]
pub struct PyOA {
    inner: OA,
}

#[pymethods]
impl PyOA {
    /// Get the number of runs.
    #[getter]
    fn runs(&self) -> usize {
        self.inner.runs()
    }

    /// Get the number of factors.
    #[getter]
    fn factors(&self) -> usize {
        self.inner.factors()
    }

    /// Get the strength.
    #[getter]
    fn strength(&self) -> u32 {
        self.inner.strength()
    }

    /// Get the data as a list of lists.
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for row in self.inner.data().rows() {
            list.append(PyList::new(py, row)?)?;
        }
        Ok(list)
    }

    /// Check balance.
    fn is_balanced(&self) -> bool {
        let report = self.inner.balance_report();
        report.factor_balance.iter().all(|&b| b)
    }
}

/// Construct an orthogonal array.
#[pyfunction]
#[pyo3(signature = (levels, factors, strength=2))]
fn construct(levels: u32, factors: usize, strength: u32) -> PyResult<PyOA> {
    let oa = OABuilder::new()
        .levels(levels)
        .factors(factors)
        .strength(strength)
        .build()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    Ok(PyOA { inner: oa })
}

/// Construct a mixed-level orthogonal array.
#[pyfunction]
#[pyo3(signature = (levels, strength=2))]
fn construct_mixed(levels: Vec<u32>, strength: u32) -> PyResult<PyOA> {
    let oa = OABuilder::new()
        .mixed_levels(levels)
        .strength(strength)
        .build()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    Ok(PyOA { inner: oa })
}

/// The Taguchi Python module.
#[pymodule]
fn taguchi(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOAParams>()?;
    m.add_class::<PyOA>()?;
    m.add_function(wrap_pyfunction!(construct, m)?)?;
    m.add_function(wrap_pyfunction!(construct_mixed, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;
    use std::ffi::CStr;

    /// Run Python `code` with the `taguchi` module bound as a global.
    fn run_python(code: &CStr) {
        Python::initialize();
        Python::attach(|py| {
            let globals = PyDict::new(py);
            globals
                .set_item("taguchi", pyo3::wrap_pymodule!(taguchi)(py))
                .unwrap();
            if let Err(err) = py.run(code, Some(&globals), None) {
                err.print(py);
                panic!("Python code failed: {err}");
            }
        });
    }

    #[test]
    fn construct_returns_an_orthogonal_array() {
        run_python(
            c"
oa = taguchi.construct(3, 4)
assert (oa.runs, oa.factors, oa.strength) == (9, 4, 2)
rows = oa.data()
assert isinstance(rows, list) and len(rows) == 9
assert all(isinstance(row, list) and len(row) == 4 for row in rows)
assert all(value in (0, 1, 2) for row in rows for value in row)
assert oa.is_balanced()
assert type(oa).__name__ == 'OA'
",
        );
    }

    #[test]
    fn construct_takes_strength_by_keyword() {
        run_python(
            c"
oa = taguchi.construct(levels=3, factors=4, strength=3)
assert (oa.runs, oa.strength) == (27, 3)
",
        );
    }

    #[test]
    fn construct_mixed_returns_an_orthogonal_array() {
        run_python(
            c"
oa = taguchi.construct_mixed([2, 2, 2, 4])
assert oa.factors == 4 and oa.strength == 2
assert [len(set(column)) for column in zip(*oa.data())] == [2, 2, 2, 4]
assert oa.is_balanced()
",
        );
    }

    #[test]
    fn invalid_parameters_raise_value_error() {
        run_python(
            c"
try:
    taguchi.construct(0, 3)
except ValueError:
    pass
else:
    raise AssertionError('expected ValueError')
",
        );
    }

    #[test]
    fn module_exports_its_classes_and_functions() {
        run_python(
            c"
for name in ('OA', 'OAParams', 'construct', 'construct_mixed'):
    assert hasattr(taguchi, name), name
",
        );
    }
}
