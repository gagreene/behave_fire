"""A fuel registry holds scalar values on every backend: reals, booleans for flags, and strings for text."""

import copy
import pickle
import warnings
from collections import OrderedDict, UserDict
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from behave_fire import BehaveRun, FuelModels
from behave_fire.components.fuel_models import FuelModels as PythonFuelModels

BACKENDS = ["python", pytest.param("rust", marks=pytest.mark.rust), pytest.param("auto", marks=pytest.mark.rust)]
REGISTRY_CLASSES = [PythonFuelModels, pytest.param("rust", marks=pytest.mark.rust)]
PHYSICAL_FIELDS = ["fuel_bed_depth", "moisture_of_extinction_dead", "heat_of_combustion_dead",
                   "heat_of_combustion_live", "dead_1h", "dead_10h", "dead_100h", "live_herb", "live_woody", "savr_1h",
                   "savr_live_herb", "savr_live_woody"]
# Setter parameter (after the number, code and name) -> the registry field it fills; unit enums are not fields.
SETTER_FIELDS = {"fuel_bed_depth": "fuel_bed_depth", "moisture_of_extinction_dead": "moisture_of_extinction_dead",
                 "heat_of_combustion_dead": "heat_of_combustion_dead",
                 "heat_of_combustion_live": "heat_of_combustion_live", "fuel_load_one_hour": "dead_1h",
                 "fuel_load_ten_hour": "dead_10h", "fuel_load_hundred_hour": "dead_100h",
                 "fuel_load_live_herbaceous": "live_herb", "fuel_load_live_woody": "live_woody",
                 "savr_one_hour": "savr_1h", "savr_live_herbaceous": "savr_live_herb",
                 "savr_live_woody": "savr_live_woody",
                 "is_dynamic": "is_dynamic", "code": "code", "name": "name"}
ACCEPTED_NUMBERS = [3, 3., np.float64(3.), np.float32(3.), np.int64(3), np.int8(3), np.uint16(3)]
COMPLEX_VALUES = [12 + 0j, 12 + 5j, 0j, np.complex128(12 + 0j), np.complex128(12 + 5j), np.complex64(12 + 1j)]
CONTAINER_VALUES = [np.array(3.), np.array([3.]), np.array(3., dtype=object), np.array([3.], dtype=object),
                    np.ma.array([3.]), np.ma.array(3., mask=True), [3.], (3.,), {"c": 3.}, {3.}, frozenset({3.}),
                    np.array([5j], dtype=object), np.ma.array([5j], dtype=object, mask=[True]), [1 + 0j]]
NON_NUMBERS = ["3", b"3", None, True, np.True_, Decimal(3), np.timedelta64(3, "D"), np.timedelta64(72, "h"),
               UserDict(), UserDict({"value": 5j})]
INVALID_PHYSICAL = COMPLEX_VALUES + CONTAINER_VALUES + NON_NUMBERS
INVALID_FLAGS = [1, 0, 1., "x", None, [True], (True,), {"a": True}, {}, np.array(True), 0j, 5j, np.complex64(1 + 0j),
                 UserDict(), UserDict({"value": 5j})]
INVALID_TEXT = [1, 1j, np.complex64(1 + 0j), b"x", None, ["a"], np.array("a"), {"a": 1},
                UserDict(), UserDict({"value": 5j})]
SETTER_ARGS = (0, .2, 0, 8000, 8000, 0, .1, .05, .05, .02, .02, 0, 2000, 1500, 1500, 0, False)
SETTER_NAMES = list(SETTER_FIELDS)[:-3]


class SlottedFuelModels(PythonFuelModels):
    __slots__ = ("label",)


class SlotBackedRegistry(SlottedFuelModels):
    __slots__ = ("fuel_models_",)


def _cell():
    return dict(fuel_model_grid=np.array([[256]]), m1h=np.array([[.06]]), m10h=np.array([[.07]]),
                m100h=np.array([[.08]]), mlh=np.array([[.6]]), mlw=np.array([[.9]]), wind_speed=np.array([[10.]]),
                wind_speed_units=6, wind_direction=np.array([[225.]]), wind_orientation_mode="RelativeToNorth",
                slope=np.array([[10.]]), slope_units=1, aspect=np.array([[180.]]), canopy_cover=np.array([[.4]]),
                canopy_height=np.array([[15.]]), crown_ratio=np.array([[.55]]), wind_height_mode="TenMeter")


def _legacy(registry):
    """Give model 256 the zero-dimensional physical values the pre-release setter stored."""
    for field in PHYSICAL_FIELDS:
        registry.fuel_models_[256][field] = np.array(float(registry.fuel_models_[256][field]))
    return registry


def _pickle_as_the_pre_release_did(monkeypatch):
    """Make pickles omit the schema marker, as those written before the scalar-only rule did."""
    monkeypatch.setattr(PythonFuelModels, "__getstate__", object.__getstate__)
    try:
        from behave_fire.rust.fuel_models import FuelModels as RustFuelModels
    except ImportError:  # the extension is absent in the Python-only run
        return
    else:
        from behave_fire.rust._serialization import NativeState

    monkeypatch.setattr(RustFuelModels, "__getstate__", NativeState.__getstate__)


def _registry_class(registry_class):
    if registry_class == "rust":
        from behave_fire.rust.fuel_models import FuelModels as registry_class
    return registry_class


def _registry_with_model_256():
    registry = FuelModels()
    assert registry.set_custom_fuel_model(256, "ZZ1", "custom", 3., 0, *SETTER_ARGS[1:])
    return registry


def _setter_call(registry_class, **replacements):
    """Call ``set_custom_fuel_model`` for model 256 with valid arguments except the named replacements."""
    names = ["fuel_bed_depth", "length_units", "moisture_of_extinction_dead", "moisture_units",
             "heat_of_combustion_dead", "heat_of_combustion_live", "heat_of_combustion_units", "fuel_load_one_hour",
             "fuel_load_ten_hour", "fuel_load_hundred_hour", "fuel_load_live_herbaceous", "fuel_load_live_woody",
             "loading_units", "savr_one_hour", "savr_live_herbaceous", "savr_live_woody", "savr_units", "is_dynamic"]
    values = dict(zip(names, (3., *SETTER_ARGS), strict=True))
    values.update(code="ZZ1", name="custom")
    values.update(replacements)
    code, name = values.pop("code"), values.pop("name")
    return registry_class().set_custom_fuel_model(256, code, name, *(values[key] for key in names))


# ---- fuel registry scalar value tests ----

@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", ACCEPTED_NUMBERS, ids=lambda value: type(value).__name__)
def test_real_python_and_numpy_numbers_are_accepted_in_physical_fields(backend, value):
    plain = _registry_with_model_256()
    boxed = _registry_with_model_256()
    boxed.fuel_models_[256]["fuel_bed_depth"] = value
    expected = BehaveRun(plain, backend=backend).do_surface_run(**_cell())["spread_rate"]
    np.testing.assert_array_equal(BehaveRun(boxed, backend=backend).do_surface_run(**_cell())["spread_rate"], expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", INVALID_PHYSICAL, ids=lambda value: f"{type(value).__name__}-{value!r}"[:48])
def test_physical_field_rejects_complex_containers_and_nonnumbers(backend, value):
    registry = _registry_with_model_256()
    registry.fuel_models_[256]["fuel_bed_depth"] = value
    with pytest.raises(TypeError, match="Fuel model 256 field fuel_bed_depth: "):
        BehaveRun(registry, backend=backend).do_surface_run(**_cell())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("field", PHYSICAL_FIELDS)
def test_every_physical_field_rejects_complex_and_a_container(backend, field):
    for value in (12 + 0j, np.array([3.])):
        registry = _registry_with_model_256()
        registry.fuel_models_[256][field] = value
        with pytest.raises(TypeError, match=f"Fuel model 256 field {field}: "):
            BehaveRun(registry, backend=backend).do_surface_run(**_cell())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("flag", ["is_dynamic", "is_defined", "is_reserved"])
def test_flags_accept_only_booleans(backend, flag):
    for value in (True, False, np.bool_(True), np.bool_(False)):
        if flag == "is_defined" and not value:
            continue
        registry = _registry_with_model_256()
        registry.fuel_models_[256][flag] = value
        BehaveRun(registry, backend=backend).do_surface_run(**_cell())
    for value in INVALID_FLAGS:
        registry = _registry_with_model_256()
        registry.fuel_models_[256][flag] = value
        with pytest.raises(TypeError, match=f"Fuel model 256 field {flag}: "):
            BehaveRun(registry, backend=backend).do_surface_run(**_cell())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("field", ["code", "name"])
def test_text_fields_accept_only_strings(backend, field):
    for value in ("ZZ1", "", np.str_("ZZ1")):
        registry = _registry_with_model_256()
        registry.fuel_models_[256][field] = value
        BehaveRun(registry, backend=backend).do_surface_run(**_cell())
    for value in INVALID_TEXT:
        registry = _registry_with_model_256()
        registry.fuel_models_[256][field] = value
        with pytest.raises(TypeError, match=f"Fuel model 256 field {field}: "):
            BehaveRun(registry, backend=backend).do_surface_run(**_cell())


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
def test_a_stored_invalid_value_is_rejected_before_a_getter_or_a_reserved_flag_is_read(registry_class):
    registry_class = _registry_class(registry_class)
    registry = registry_class()
    registry.fuel_models_[124]["fuel_bed_depth"] = np.complex128(12 + 5j)
    with pytest.raises(TypeError, match="Fuel model 124 field fuel_bed_depth: complex values are not accepted"):
        registry.get_fuelbed_depth(124, 1)
    for value in (0j, [True], np.array([0]), {"a": 1}, 0, UserDict(), UserDict({"value": 5j})):
        registry = registry_class()
        registry.fuel_models_[124]["is_reserved"] = value
        with pytest.raises(TypeError, match="Fuel model 124 field is_reserved: "):
            registry.clear_custom_fuel_model(124)
        assert 124 in registry.fuel_models_


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
@pytest.mark.parametrize("parameter", SETTER_NAMES + ["is_dynamic", "code", "name"])
def test_setters_reject_invalid_values_naming_the_field(registry_class, parameter):
    registry_class = _registry_class(registry_class)
    field = SETTER_FIELDS[parameter]
    candidates = {"is_dynamic": INVALID_FLAGS, "code": INVALID_TEXT, "name": INVALID_TEXT}.get(parameter,
                                                                                                COMPLEX_VALUES
                                                                                                + CONTAINER_VALUES
                                                                                                + NON_NUMBERS)
    for value in candidates:
        with pytest.raises(TypeError, match=f"Fuel model 256 field {field}: "):
            _setter_call(registry_class, **{parameter: value})


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
def test_setters_accept_real_numbers_booleans_and_strings(registry_class):
    registry_class = _registry_class(registry_class)
    for value in ACCEPTED_NUMBERS:
        for parameter in SETTER_NAMES:
            assert _setter_call(registry_class, **{parameter: value})
    for flag in (True, False, np.bool_(True), np.bool_(False)):
        assert _setter_call(registry_class, is_dynamic=flag)
    assert _setter_call(registry_class, code="ABC", name=np.str_("custom"))


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
def test_setters_store_a_fraction_as_the_same_float(registry_class):
    registry_class = _registry_class(registry_class)
    stored = []
    for value in (Fraction(3, 2), 1.5):
        registry = registry_class()
        assert registry.set_custom_fuel_model(256, "ZZ1", "custom", value, 0, *SETTER_ARGS[1:])
        stored.append(registry.fuel_models_[256]["fuel_bed_depth"])
    assert stored[0] == stored[1] and type(stored[0]) is float


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
def test_a_restored_legacy_registry_holds_floats_and_fresh_arrays_stay_rejected(registry_class, monkeypatch):
    _pickle_as_the_pre_release_did(monkeypatch)
    registry_class = _registry_class(registry_class)
    registry = registry_class()
    assert registry.set_custom_fuel_model(256, "ZZ1", "custom", 3., 0, *SETTER_ARGS[1:])
    expected = {field: registry.fuel_models_[256][field] for field in PHYSICAL_FIELDS}
    restored = pickle.loads(pickle.dumps(_legacy(registry)))
    for field, value in expected.items():
        assert type(restored.fuel_models_[256][field]) is float
        assert restored.fuel_models_[256][field] == value
    assert restored.get_fuelbed_depth(256) == _registry_with_model_256().get_fuelbed_depth(256)
    restored.fuel_models_[256]["fuel_bed_depth"] = np.array(3.)
    with pytest.raises(TypeError, match="Fuel model 256 field fuel_bed_depth: "):
        restored.get_fuelbed_depth(256, 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_restored_legacy_registry_runs_surface_and_the_run_snapshot_is_migrated(backend, monkeypatch):
    _pickle_as_the_pre_release_did(monkeypatch)
    registry = _registry_with_model_256()
    expected = BehaveRun(registry, backend=backend).do_surface_run(**_cell())["spread_rate"]
    registry = pickle.loads(pickle.dumps(_legacy(registry)))
    model = pickle.loads(pickle.dumps(BehaveRun(registry, backend=backend)))
    np.testing.assert_array_equal(model.do_surface_run(**_cell())["spread_rate"], expected)
    if backend == "auto":
        snapshot = model._registry_snapshot
        if snapshot is not None:
            legacy = _legacy(snapshot.to_python())
            snapshot._registry.fuel_models_.update(legacy.fuel_models_)
            restored = pickle.loads(pickle.dumps(model))
            record = restored._registry_snapshot.to_python().fuel_models_[256]
            assert all(type(record[field]) is float for field in PHYSICAL_FIELDS)


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy, lambda value: pickle.loads(pickle.dumps(value))],
                         ids=["copy", "deepcopy", "pickle"])
def test_copying_a_current_registry_neither_migrates_nor_changes_the_source(registry_class, copier):
    registry = _registry_class(registry_class)()
    registry.fuel_models_[1]["fuel_bed_depth"] = np.array(12.)
    duplicate = copier(registry)
    for candidate in (registry, duplicate):
        assert type(candidate.fuel_models_[1]["fuel_bed_depth"]) is np.ndarray
        with pytest.raises(TypeError, match="Fuel model 1 field fuel_bed_depth: "):
            candidate.get_fuelbed_depth(1)


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
def test_migration_converts_only_plain_zero_dimensional_arrays(registry_class, monkeypatch):
    _pickle_as_the_pre_release_did(monkeypatch)
    registry_class = _registry_class(registry_class)
    registry = registry_class()
    assert registry.set_custom_fuel_model(256, "ZZ1", "custom", 3., 0, *SETTER_ARGS[1:])
    registry.fuel_models_[256]["fuel_bed_depth"] = np.ma.array(12., mask=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restored = pickle.loads(pickle.dumps(registry))
    assert isinstance(restored.fuel_models_[256]["fuel_bed_depth"], np.ma.MaskedArray)
    with pytest.raises(TypeError, match="Fuel model 256 field fuel_bed_depth: "):
        restored.get_fuelbed_depth(256)


@pytest.mark.parametrize("legacy", [False, True])
def test_python_registry_restoration_preserves_subclass_state(legacy, monkeypatch):
    registry = SlottedFuelModels()
    registry.label = "saved label"
    registry._registry_schema = "instance attribute"
    if legacy:
        _pickle_as_the_pre_release_did(monkeypatch)
    for restored in (copy.copy(registry), copy.deepcopy(registry), pickle.loads(pickle.dumps(registry))):
        assert restored.label == registry.label
        assert restored._registry_schema == registry._registry_schema


def test_legacy_migration_uses_the_registry_saved_in_a_slot(monkeypatch):
    _pickle_as_the_pre_release_did(monkeypatch)
    registry = SlotBackedRegistry()
    registry.label = "saved label"
    registry.fuel_models_[1]["fuel_bed_depth"] = np.array(1.5)
    restored = pickle.loads(pickle.dumps(registry))
    assert restored.label == registry.label
    assert restored.get_fuelbed_depth(1) == 1.5
    assert type(restored.fuel_models_[1]["fuel_bed_depth"]) is float
    assert type(registry.fuel_models_[1]["fuel_bed_depth"]) is np.ndarray


@pytest.mark.parametrize("registry_class", REGISTRY_CLASSES)
@pytest.mark.parametrize("mapping_type", [OrderedDict, UserDict])
def test_legacy_migration_preserves_mapping_types_and_shared_records(registry_class, mapping_type, monkeypatch):
    _pickle_as_the_pre_release_did(monkeypatch)
    registry = _registry_class(registry_class)()
    registry.fuel_models_ = mapping_type(registry.fuel_models_)
    record = mapping_type(registry.fuel_models_[1], fuel_bed_depth=np.array(1.5))
    registry.fuel_models_[1] = registry.fuel_models_[2] = record
    migrated = copy.copy(registry)
    assert isinstance(migrated.fuel_models_, mapping_type)
    assert isinstance(migrated.get(1), mapping_type)
    assert migrated.get(1) is migrated.get(2)
    assert migrated.get(1) is not record
    assert migrated.get_fuelbed_depth(1) == 1.5
    assert type(record["fuel_bed_depth"]) is np.ndarray
    assert migrated.get(3) is registry.get(3)


@pytest.mark.rust
@pytest.mark.parametrize("field,getter", [(field, "get_" + getter) for field, getter in zip(PHYSICAL_FIELDS, (
    "fuelbed_depth", "moisture_of_extinction_dead", "heat_of_combustion_dead", "heat_of_combustion_live",
    "fuel_load_one_hour", "fuel_load_ten_hour", "fuel_load_hundred_hour", "fuel_load_live_herbaceous",
    "fuel_load_live_woody", "savr_one_hour", "savr_live_herbaceous", "savr_live_woody"), strict=True)])
def test_rust_unit_getters_accept_valid_real_scalars(field, getter):
    python, rust = PythonFuelModels(), _registry_class("rust")()
    python[1][field] = rust[1][field] = Fraction(3, 2)
    assert getattr(rust, getter)(1) is rust[1][field]
    np.testing.assert_allclose(getattr(rust, getter)(1, 1), getattr(python, getter)(1, 1))


def test_complex_calculation_inputs_are_not_registry_data():
    cell = _cell()
    cell.update(fuel_model_grid=np.array([[124]]), wind_speed=np.array([[10. + 0j]]))
    with pytest.warns(np.exceptions.ComplexWarning):
        result = BehaveRun(FuelModels(), backend="python").do_surface_run(**cell)
    assert np.isfinite(result["spread_rate"]).all()
