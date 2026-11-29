"""Independent output dependencies must not acquire unrelated input axes."""

import numpy as np
import pytest

pytestmark = pytest.mark.rust


# ---- independent shape dependency tests ----

def test_crown_ratio_fields_allow_independent_shapes():
    from behave_fire.components import crown as reference
    from behave_fire.rust import crown

    inputs = dict(surface_fli=np.ones(2), crown_ros=np.ones(3), critical_surface_fli=2., critical_crown_ros=4.)
    expected=reference.calculate_crown_fire_ratios(**inputs)
    actual=crown.calculate_crown_fire_ratios(**inputs)
    for key in actual:
        assert actual[key].shape==expected[key].shape
        np.testing.assert_allclose(actual[key],expected[key])


def test_crown_surface_fire_with_scalar_shape_returns_one_cell():
    from behave_fire.components import crown as reference
    from behave_fire.components.fuel_models import FuelModels
    from behave_fire.components.fuel_models_array import build_fuel_lookup_arrays
    from behave_fire.rust import crown

    arguments = (build_fuel_lookup_arrays(FuelModels()), (), .06, .07, .08, .6, .9, 10., 6, 0.,
                 "RelativeToUpslope", 0., 0., 25.)
    expected = reference.calculate_crown_surface_fire(*arguments)
    actual = crown.calculate_crown_surface_fire(*arguments)
    assert actual["crown_fire_spread_rate"].shape == expected["crown_fire_spread_rate"].shape == (1,)
    np.testing.assert_allclose(actual["crown_fire_spread_rate"], expected["crown_fire_spread_rate"])


def test_crowning_surface_fire_spread_rate_honors_an_explicit_shape():
    from behave_fire.components import crown as reference
    from behave_fire.components import fuel_models_array
    from behave_fire.components.fuel_models import FuelModels
    from behave_fire.components.surface import (
        build_particle_arrays,
        calculate_fuelbed_intermediates,
        calculate_reaction_intensity,
    )
    from behave_fire.rust import crown

    lut = fuel_models_array.build_fuel_lookup_arrays(FuelModels())
    particles = build_particle_arrays(lut=lut, fuel_model_grid=np.array([10], dtype=np.int32), m1h=np.array([.06]),
                                      m10h=np.array([.07]), m100h=np.array([.08]), mlh=np.array([.6]),
                                      mlw=np.array([.9]))
    bed = calculate_fuelbed_intermediates(p=particles)
    reaction = calculate_reaction_intensity(ib=bed)
    expected = reference.calculate_crowning_surface_fire_spread_rate(reaction, bed, 2., (3,), 25.)
    actual = crown.calculate_crowning_surface_fire_spread_rate(reaction, bed, 2., (3,), 25.)
    assert np.shape(actual) == np.shape(expected) == (3,)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_crowning_surface_fire_spread_rate_ignores_the_unused_bed_depth_shape():
    from behave_fire.components import crown as reference
    from behave_fire.components import fuel_models_array
    from behave_fire.components.fuel_models import FuelModels
    from behave_fire.components.surface import (
        build_particle_arrays,
        calculate_fuelbed_intermediates,
        calculate_reaction_intensity,
    )
    from behave_fire.rust import crown

    lut = fuel_models_array.build_fuel_lookup_arrays(FuelModels())
    particles = build_particle_arrays(lut=lut, fuel_model_grid=np.array([10], dtype=np.int32), m1h=np.array([.06]),
                                      m10h=np.array([.07]), m100h=np.array([.08]), mlh=np.array([.6]),
                                      mlw=np.array([.9]))
    bed = calculate_fuelbed_intermediates(p=particles)
    reaction = calculate_reaction_intensity(ib=bed)
    wide = dict(bed, depth=np.array([1., 2.]))
    for shape in ((3,), (3, 1), 3, np.int64(3)):
        expected = reference.calculate_crowning_surface_fire_spread_rate(reaction, wide, 2., shape, 25.)
        actual = crown.calculate_crowning_surface_fire_spread_rate(reaction, wide, 2., shape, 25.)
        assert np.shape(actual) == np.shape(expected), shape
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pressure_unit_boolean_index_keeps_its_reference_axes():
    from behave_fire.components import vapor_pressure_deficit_calculator as reference
    from behave_fire.rust import vapor_pressure_deficit_calculator as native

    expected=reference.calculate_vpd(25.,1,.5,0,True)
    actual=native.calculate_vpd(25.,1,.5,0,True)
    for key in expected:
        assert actual[key].shape==expected[key].shape,key
        np.testing.assert_allclose(actual[key],expected[key],rtol=1e-9,atol=1e-12)


def test_rate_vector_wind_component_ignores_slope_shape():
    from behave_fire.components import surface as reference
    from behave_fire.rust import surface

    for slope_phi in (np.array(.1), np.array([.1, .2, .3]), np.array([])):
        inputs = dict(no_wind_no_slope_spread_rate=np.array(2.), wind_phi=np.array(.5), slope_phi=slope_phi,
                      wind_direction=np.array(90.), wind_orientation_mode="RelativeToUpslope")
        expected = reference.calculate_surface_rate_vector(**inputs)
        actual = surface.calculate_surface_rate_vector(**inputs)
        for key in expected:
            assert actual[key].shape == np.shape(expected[key]), (key, slope_phi.shape)
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12, err_msg=key)


def test_reaction_accepts_only_the_fields_it_reads():
    import json

    from behave_fire.components import surface as reference
    from behave_fire.rust import surface
    from parity_support import ROOT, decode

    cases=json.loads((ROOT/'tests/data/rust_port/surface.json').read_text())['cases']
    values=decode(next(case for case in cases if case['id']=='calculate_reaction_intensity/baseline')['inputs'])['ib']
    names=('sigma','relative_packing_ratio','w_moist_dead','w_moist_live','moe_dead','moe_live','w_silica_dead','w_silica_live','wfl_dead','wfl_live','w_heat_dead','w_heat_live')
    partial={name:values[name] for name in names}
    expected=reference.calculate_reaction_intensity(partial)
    actual=surface.calculate_reaction_intensity(partial)
    np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-12)


def test_reaction_ignores_unrelated_dictionary_arrays():
    import json

    from behave_fire.components import surface as reference
    from behave_fire.rust import surface
    from parity_support import ROOT, decode

    cases=json.loads((ROOT/'tests/data/rust_port/surface.json').read_text())['cases']
    values=decode(next(case for case in cases if case['id']=='calculate_reaction_intensity/baseline')['inputs'])['ib']
    values['unrelated_metadata']=np.ones((3,4))
    expected=reference.calculate_reaction_intensity(values)
    actual=surface.calculate_reaction_intensity(values)
    assert actual.shape==expected.shape
    np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-12)


def test_safety_separation_survives_empty_personnel_array():
    from behave_fire.components import safety as reference
    from behave_fire.rust import safety

    arguments=(5.,np.empty(0),50.,1.,300.)
    expected=reference.calculate_safety_zone(*arguments)
    actual=safety.calculate_safety_zone(*arguments)
    assert actual['separation_distance'].shape==expected['separation_distance'].shape
    np.testing.assert_allclose(actual['separation_distance'],expected['separation_distance'])
    assert actual['area'].shape==(0,)


def test_surface_intermediates_keep_their_own_grid_shape():
    from behave_fire.python import BehaveRun as PythonRun
    from behave_fire.python import FuelModels as PythonFuels
    from behave_fire.rust import BehaveRun, FuelModels

    inputs=dict(fuel_model_grid=np.array([124,124]),m1h=np.full(2,.06),m10h=np.full(2,.07),m100h=np.full(2,.08),mlh=np.full(2,.6),mlw=np.full(2,.9),wind_speed=np.ones((3,1)),wind_speed_units=5,wind_direction=0.,wind_orientation_mode='RelativeToUpslope',slope=10.)
    expected=PythonRun(PythonFuels()).do_surface_run(**inputs)
    actual=BehaveRun(FuelModels()).do_surface_run(**inputs)
    for key in expected:
        assert actual[key].shape==expected[key].shape,key
        np.testing.assert_allclose(actual[key],expected[key],rtol=1e-9,atol=1e-12,err_msg=key)


def test_unused_user_waf_is_ignored_in_crown_ratio_mode():
    from behave_fire.components import surface as reference
    from behave_fire.rust import surface

    inputs = dict(canopy_cover=np.full(3, .4), canopy_height=np.full(3, 15.), crown_ratio=np.full(3, .55),
                  depth=np.full(3, 1.), waf_method="UseCrownRatio", user_waf=np.array([.3, .4]))
    expected = reference.calculate_surface_wind_adjustment_factor(**inputs)
    actual = surface.calculate_surface_wind_adjustment_factor(**inputs)
    assert actual.shape == expected.shape == (3,)
    np.testing.assert_allclose(actual, expected)


def test_upslope_direction_ignores_aspect_shape():
    from behave_fire.components import surface as reference
    from behave_fire.rust import surface

    inputs=dict(x_component=np.ones(2), y_component=np.ones(2), rate_vector=np.ones(2),
        wind_orientation_mode="RelativeToUpslope",aspect=np.ones(3))
    expected=reference.calculate_direction_of_max_spread(**inputs)
    actual=surface.calculate_direction_of_max_spread(**inputs)
    assert actual.shape==expected.shape
    np.testing.assert_allclose(actual,expected)


def test_user_waf_ignores_unrelated_canopy_shape():
    from behave_fire.components import surface as reference
    from behave_fire.rust import surface

    inputs=dict(canopy_cover=np.ones(2),canopy_height=np.ones(3),crown_ratio=np.ones(4),depth=np.ones(5),waf_method="UserInput",user_waf=np.array([.2]))
    expected=reference.calculate_surface_wind_adjustment_factor(**inputs)
    actual=surface.calculate_surface_wind_adjustment_factor(**inputs)
    assert actual.shape==expected.shape
    np.testing.assert_allclose(actual,expected)


def test_crowning_surface_fire_spread_rate_rejects_boolean_shapes_like_the_reference():
    from behave_fire.components import crown as reference
    from behave_fire.components import fuel_models_array
    from behave_fire.components.fuel_models import FuelModels
    from behave_fire.components.surface import (
        build_particle_arrays,
        calculate_fuelbed_intermediates,
        calculate_reaction_intensity,
    )
    from behave_fire.rust import crown

    lut = fuel_models_array.build_fuel_lookup_arrays(FuelModels())
    particles = build_particle_arrays(lut=lut, fuel_model_grid=np.array([10], dtype=np.int32), m1h=np.array([.06]),
                                      m10h=np.array([.07]), m100h=np.array([.08]), mlh=np.array([.6]),
                                      mlw=np.array([.9]))
    bed = calculate_fuelbed_intermediates(p=particles)
    reaction = calculate_reaction_intensity(ib=bed)
    for shape in ((False,), False, (True,), (np.bool_(True),)):
        with pytest.raises(TypeError):
            reference.calculate_crowning_surface_fire_spread_rate(reaction, bed, 2., shape, 25.)
        with pytest.raises(TypeError):
            crown.calculate_crowning_surface_fire_spread_rate(reaction, bed, 2., shape, 25.)
