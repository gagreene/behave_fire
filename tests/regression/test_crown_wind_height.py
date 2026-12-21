"""Crown formerly treated a declared 10 m Surface wind as 20 ft wind."""

from importlib import import_module

import numpy as np
import pytest

from behave_fire import BehaveRun, FuelModels, available_backends, get_backend
from behave_fire.components.behave_units import speed_from_base, speed_to_base

_ROUTES = [
    'python',
    'auto',
    'explicit-python',
    pytest.param('rust', marks=pytest.mark.rust),
    pytest.param('explicit-rust', marks=pytest.mark.rust),
]


def _assert_crown_equivalent(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert actual[key].dtype == value.dtype
        assert actual[key].shape == value.shape
        if key == 'fire_type':
            np.testing.assert_array_equal(actual[key], value, err_msg=key)
        else:
            np.testing.assert_allclose(actual[key], value, rtol=5e-13, atol=0, err_msg=key)


def _fm204(wind, units=6, fuel_model_grid=204, canopy_base_height=12):
    return dict(fuel_model_grid=fuel_model_grid, m1h=6, m10h=8, m100h=10, mlh=65, mlw=90, moisture_units=1,
                wind_speed=wind, wind_speed_units=units, wind_direction=270, wind_orientation_mode='RelativeToNorth',
                slope=0, aspect=0, canopy_height=16, canopy_height_units=4, canopy_base_height=canopy_base_height,
                canopy_base_height_units=4)


def _runner(route):
    fuels = FuelModels()
    if route.startswith('explicit-'):
        backend = route.removeprefix('explicit-')
        run = import_module(f'behave_fire.{backend}').BehaveRun(fuels)
        assert type(run).__module__ == ('behave_fire.behave' if backend == 'python' else 'behave_fire.rust.core')
        return run, backend
    backend = available_backends()[-1] if route == 'auto' else route
    return BehaveRun(fuels, backend=route), backend


# ---- crown component wind height ----

@pytest.mark.parametrize('backend', ['python', pytest.param('rust', marks=pytest.mark.rust)])
def test_fixed_crown_waf_and_open_wind_geometry(backend):
    run, _ = _runner(f'explicit-{backend}')
    crown = get_backend(backend).crown
    wind = np.array([[0.0, 10.0], [14.0, 40.0]])
    shape = wind.shape
    moisture = tuple(np.full(shape, value) for value in (0.06, 0.08, 0.10, 0.65, 0.90))
    controls = (6, 270, 'RelativeToNorth', 0, 0, 52)
    open_wind = speed_to_base(wind, 6)
    twenty = crown.calculate_crown_surface_fire(run._lut, shape, *moisture, wind, *controls)
    for alias in ('TenMeter', 'TenMetre', '10m'):
        ten = crown.calculate_crown_surface_fire(run._lut, shape, *moisture, wind * 1.15, *controls, alias)
        np.testing.assert_allclose(ten['crown_surface']['midflame_wind_speed'], 0.4 * open_wind, rtol=5e-13, atol=0)
        np.testing.assert_allclose(ten['crown_length_to_width_ratio'],
                                   1 + 0.125 * speed_from_base(open_wind, 5), rtol=5e-13, atol=0)
        np.testing.assert_allclose(ten['crown_fire_spread_rate'], twenty['crown_fire_spread_rate'], rtol=5e-13, atol=0)

    inputs = _fm204(wind)
    inputs['fuel_model_grid'] = np.full(shape, 204)
    inputs.update(zip(('m1h', 'm10h', 'm100h', 'mlh', 'mlw'), moisture, strict=True))
    inputs['moisture_units'] = 0
    supplied = run.do_surface_run(**inputs, canopy_cover=0.55, crown_ratio=0.25)
    args = (supplied, run._lut, inputs['fuel_model_grid'], *moisture)
    tail = (6, 270, 'RelativeToNorth', 0, 0, 0, 39, 52, 0.011, 100)
    legacy = crown.run_crown_fire(*args, wind, *tail)
    _assert_crown_equivalent(crown.run_crown_fire(*args, wind * 1.15, *tail, 'TenMeter'), legacy)


# ---- crown model wind height ----

@pytest.mark.parametrize('route', _ROUTES)
@pytest.mark.parametrize('cover', [55.0, 75.0])
@pytest.mark.filterwarnings('ignore:Rust backend .*using Python:behave_fire.BehaveBackendWarning')
def test_fm204_equivalent_heights_and_legacy_positional_call(route, cover):
    run, backend = _runner(route)
    settings = dict(canopy_cover=cover, canopy_cover_units=1, crown_ratio=0.25)
    crown_settings = dict(canopy_bulk_density=0.18, canopy_bulk_density_units=1)
    twenty_surface = run.do_surface_run(**_fm204(14), **settings)
    ten_surface = run.do_surface_run(**_fm204(16.1), **settings, wind_height_mode='TenMeter')
    legacy = run.do_crown_run(twenty_surface, 204, 6, 8, 10, 65, 90, 14, 6, 270, 'RelativeToNorth',
                              0, 0, 1, 0, 12, 4, 16, 4, 0.18, 1, 100, None)
    ten = run.do_crown_run(ten_surface, **_fm204(16.1), **crown_settings, wind_height_mode='TenMeter')
    twenty = run.do_crown_run(twenty_surface, **_fm204(14), **crown_settings, wind_height_mode='TwentyFoot')
    if isinstance(run, BehaveRun):
        assert run.backend_in_use == backend
    _assert_crown_equivalent(ten, legacy)
    for alias in ('TenMetre', '10m'):
        result = run.do_crown_run(ten_surface, **_fm204(16.1), **crown_settings, wind_height_mode=alias)
        for key in ten:
            np.testing.assert_array_equal(result[key], ten[key], err_msg=key)
    for key in legacy:
        np.testing.assert_array_equal(twenty[key], legacy[key], err_msg=key)
    if cover == 55:
        np.testing.assert_allclose(speed_from_base(ten_surface['spread_rate'], 3), [12.647080024582769], rtol=5e-10)
    np.testing.assert_allclose(speed_from_base(ten['crown_fire_spread_rate'], 3), [6.42846025257965], rtol=5e-10)


@pytest.mark.parametrize('route', ['python', pytest.param('rust', marks=pytest.mark.rust)])
def test_spatial_wind_in_alternate_units_and_explicit_surface_waf(route):
    run, _ = _runner(route)
    wind = np.array([[0., 14.], [40., 90.]]) / 3.6
    grid = np.full(wind.shape, 204)
    crown_settings = dict(canopy_bulk_density=np.array([[0.18, 0.18], [0.18, 0.4]]), canopy_bulk_density_units=1)
    surface_settings = dict(canopy_cover=0.55, crown_ratio=0.25, waf_method='UserInput', user_waf=0.2)
    twenty_inputs = _fm204(wind, 2, grid, np.array([[12., 12.], [2., 1.]]))
    for name in ('m1h', 'm10h', 'm100h', 'mlh', 'mlw'):
        twenty_inputs[name] = np.full(wind.shape, twenty_inputs[name])
    ten_inputs = dict(twenty_inputs, wind_speed=wind * 1.15, wind_height_mode='TenMeter')
    twenty_surface = run.do_surface_run(**twenty_inputs, **surface_settings)
    ten_surface = run.do_surface_run(**ten_inputs, **surface_settings)
    twenty = run.do_crown_run(twenty_surface, **twenty_inputs, **crown_settings)
    ten = run.do_crown_run(ten_surface, **ten_inputs, **crown_settings)
    _assert_crown_equivalent(ten, twenty)
    np.testing.assert_array_equal(ten['crown_length_to_width_ratio'][0, 0], 1.0)
    bad_inputs = dict(twenty_inputs, wind_speed=wind / 1.15)
    double_converted = run.do_crown_run(twenty_surface, **bad_inputs, **crown_settings)
    assert np.all(ten['crown_fire_spread_rate'][wind > 0] > double_converted['crown_fire_spread_rate'][wind > 0])


@pytest.mark.parametrize('route', ['python', pytest.param('rust', marks=pytest.mark.rust)])
def test_zero_wind_unsheltered_crown_is_finite_and_round(route):
    run, _ = _runner(route)
    inputs = _fm204(0)
    surface = run.do_surface_run(**inputs, canopy_cover=0.55, crown_ratio=0.25)
    assert surface['midflame_wind_speed'].item() == 0.0
    crown_settings = dict(canopy_bulk_density=0.18, canopy_bulk_density_units=1)
    twenty = run.do_crown_run(surface, **inputs, **crown_settings)
    ten = run.do_crown_run(surface, **inputs, **crown_settings, wind_height_mode='TenMeter')
    assert twenty['crown_length_to_width_ratio'].item() == 1.0
    assert np.isfinite(twenty['crown_fire_spread_rate']).all()
    assert twenty['fire_type'].item() == 0
    for key in twenty:
        np.testing.assert_array_equal(ten[key], twenty[key], err_msg=key)
