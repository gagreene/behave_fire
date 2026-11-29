"""Fuel identifier arrays must have a numeric dtype on every backend; an object array is rejected."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from behave_fire import BehaveRun, FuelModels
from behave_fire.components.fuel_models_array import _fuel_model_indices

BACKENDS = ["python", pytest.param("rust", marks=pytest.mark.rust), pytest.param("auto", marks=pytest.mark.rust)]
OBJECT_ELEMENTS = [124, 124., 256.5, Decimal(124), Decimal("256.000000000000000001"), Fraction(124), "7", b"7", None,
                   np.int64(124), np.float64(124.), True, 5 + 0j, [124], (124,), np.array(124),
                   np.ma.array(124, mask=True), np.ma.masked, 10 ** 400]
NUMERIC_GRIDS = [np.array([[124]]), np.array([[124]], dtype=np.int8), np.array([[124]], dtype=np.uint8),
                 np.array([[124]], dtype=np.int32), np.array([[124.]]), np.array([[124.]], dtype=np.float32)]
OUTSIDE_THE_TABLE = [0, -1, 257, 300, 10 ** 6]


def _cell(grid):
    return dict(fuel_model_grid=grid, m1h=np.array([[.06]]), m10h=np.array([[.07]]), m100h=np.array([[.08]]),
                mlh=np.array([[.6]]), mlw=np.array([[.9]]), wind_speed=np.array([[10.]]), wind_speed_units=6,
                wind_direction=np.array([[225.]]), wind_orientation_mode="RelativeToNorth", slope=np.array([[10.]]),
                slope_units=1, aspect=np.array([[180.]]), canopy_cover=np.array([[.4]]),
                canopy_height=np.array([[15.]]), crown_ratio=np.array([[.55]]), wind_height_mode="TenMeter")


def _object_grid(element):
    grid = np.empty((1, 1), dtype=object)
    grid[0, 0] = element
    return grid


def _spread(backend, grid):
    return float(BehaveRun(FuelModels(), backend=backend).do_surface_run(**_cell(grid))["spread_rate"][0, 0])


# ---- fuel identifier dtype tests ----

@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("element", OBJECT_ELEMENTS, ids=lambda element: f"{type(element).__name__}-{element!r}"[:40])
def test_an_object_array_is_rejected_whatever_its_elements(backend, element):
    # A complex element meets the complex-input guards of the explicit Rust and auto routes first, so only
    # the exception type is shared there; every other element reports the dtype.
    complex_element = isinstance(element, complex)
    pattern = None if complex_element and backend != "python" else "numeric dtype, not object"
    with pytest.raises(TypeError, match=pattern):
        _spread(backend, _object_grid(element))


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_object_array_of_integers_is_rejected(backend):
    with pytest.raises(TypeError, match="numeric dtype, not object"):
        _spread(backend, np.array([[124]], dtype=object))
    with pytest.raises(TypeError, match="numeric dtype, not object"):
        _spread(backend, np.array([[124]]).astype(object))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_list_that_numpy_stores_as_objects_is_rejected(backend):
    with pytest.raises(TypeError, match="numeric dtype, not object"):
        _spread(backend, [[Decimal(124)]])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("grid", NUMERIC_GRIDS, ids=lambda grid: str(grid.dtype))
def test_numeric_identifier_arrays_keep_their_results(backend, grid):
    assert _spread(backend, grid) == _spread("python", np.array([[124]])) > 0.


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", OUTSIDE_THE_TABLE)
def test_integer_identifiers_outside_the_table_select_the_undefined_row(backend, value):
    assert _spread(backend, np.array([[value]], dtype=np.int64)) == 0.


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_float_identifiers_select_the_undefined_row(backend, value):
    assert _spread(backend, np.array([[value]])) == 0.


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_crown_input_helper_rejects_object_arrays_and_keeps_numeric_ones(backend):
    from behave_fire.components import crown as python_crown
    from behave_fire.rust import crown as rust_crown
    helper = python_crown if backend == "python" else rust_crown
    for grid in (np.array([256.5], dtype=object), np.array([124], dtype=object), [Decimal(124)]):
        with pytest.raises(TypeError):
            helper.coerce_crown_fire_inputs(grid, 0., 0., 0.)
    assert helper.coerce_crown_fire_inputs(np.array([124.]), 0., 0., 0.)["fm_grid"].tolist() == [124]


def test_the_shared_lookup_rejects_object_arrays_and_keeps_numeric_ones():
    for value in (np.array([5], dtype=object), [Decimal(5)], np.array([[5, 6]], dtype=object)):
        with pytest.raises(TypeError, match="numeric dtype, not object"):
            _fuel_model_indices(value, 257)
    assert _fuel_model_indices(np.array([5, 300, 0, 256]), 257).tolist() == [5, 0, 0, 256]
    assert _fuel_model_indices(np.array([5.5, float("nan")]), 257).tolist() == [5, 0]
    assert _fuel_model_indices(7, 257).tolist() == 7
