# behave-fire

`behave-fire` is a standalone Rust library for wildfire behavior modeling based
on the US Forest Service [Behave system](https://www.firelab.org/project/behave).
Calculate surface spread, crown fire behavior, and fire effects for a single
cell or a raster. The crate includes fuel and species data, typed unit
conversions, and checked inputs for scalar and grid calculations.

## Models and tools

| Module | Capability |
| --- | --- |
| Surface fire | Spread rate, flame length, fireline intensity, heat per unit area, and fire geometry |
| Crown fire | Initiation, active and passive spread, canopy fraction burned, and fire-type classification |
| Fire effects | Crown scorch and tree mortality, firebrand spotting and ignition probability, and safety zones |
| Support tools | Fine dead fuel moisture, vapor pressure deficit, slope, ellipse geometry, and unit conversions |
| Raster calculations | Surface and Crown plans, per-cell stage overrides, validity masks, and tile evaluation |

The crate targets Rust 1.78 and edition 2021 and has zero runtime and build
dependencies. Applications use the crate directly from Rust. The Python
distribution uses the same core through a separate binding crate and has its
own version.

## Quick start

This example runs fuel model 124 with a 5 mph wind measured at the default
height of 20 ft. Spread rate is returned in feet per minute.

```rust
use behave_fire::{
    engine::{PreparedFuels, SurfaceCell, SurfaceOptions, SurfacePlan, SurfaceTweaks},
    units::SpeedUnit,
    FuelModels,
};

let fuels = PreparedFuels::from_registry(&FuelModels::default());
let plan = SurfacePlan::new(SurfaceOptions::default());
let mut input = SurfaceCell::new(124);
input.wind_speed = SpeedUnit::MilesPerHour.to_base(5.0);
let result = plan.run_cell(&input, fuels.for_grid(124), SurfaceTweaks::default());
assert!(result.spread_rate.is_finite());
```

For winds measured at 10 m, set `SurfaceOptions.wind_height` to
`WindHeight::TenMeter` in both the Surface and Crown plans. Use the same
measurement height when passing Surface results into Crown calculations.

Run `cargo run --example standalone` from the crate directory for a complete
Surface and mortality example with default and custom fuel models.

## Raster calculations and stage injection

`raster::SurfaceRaster` and `raster::CrownRaster` run a plan over a grid. The
borrowed `SurfaceColumns` and `CrownColumns` accept a uniform `PerCell::Scalar`
or a row-major slice with one value per cell. The engine validates column lengths
before calculation or worker startup and returns owned typed output columns.
Each worker builds the current cell on the stack.

`SurfaceTweakColumns` and `CrownTweakColumns` apply per-cell overrides at the
stage that produces the value, so downstream outputs use the override.
`run_from_fuelbeds` resumes from edited `FuelbedColumns`. An optional native
`validity` column marks skipped cells with NaN physical outputs and a fire
classification of `-1`. `run_tile` processes a caller-chosen range and returns
results in their original logical order. Callers handle raster file I/O.

Run `cargo run --example raster_tweaks` to see reaction intensity overrides,
a validity mask, and tile evaluation on a small raster.

### Grid shapes and workers

```rust
use behave_fire::{GridOutput, GridShape, PerCell};

let shape = GridShape::new(vec![2, 3])?;
let wind = PerCell::Scalar(4.0_f64);
wind.validate(&shape, "wind")?;
assert_eq!(wind.get(5), Some(&4.0));

let output = GridOutput::new(shape, vec![false; 6])?;
assert_eq!(output.shape().dimensions(), &[2, 3]);
assert_eq!(output.cells(), &[false; 6]);
# Ok::<(), behave_fire::BehaveError>(())
```

An empty dimension list represents one scalar cell. A zero-length dimension
represents an empty grid. The engine checks nonzero dimension products and field
lengths before calculation. `GridOutput<R>` is intended for small generic
results. `SurfaceBatch` and `CrownBatch` use named per-field vectors for larger
batches.

`effective_worker_count` caps positive requests by the logical work count. Zero
requests use available parallelism, and empty work needs no workers. The core
accepts unsigned counts; bindings validate signed and dynamically typed inputs.

## Fuel models, units, and missing values

Fuel IDs 1 through 256 are supported. `PreparedFuels::from_registry` creates
257 lookup rows, with row zero undefined. IDs outside that range select row zero
and retain the existing undefined-fuel zero-spread behavior. Custom registration
outside 1–256 returns false, and reserved models cannot be overwritten. A defined
custom model at ID 256 is used normally and can produce nonzero spread.

Rust defines the fuel ID behavior at these boundaries. The pinned C++ Surface
calculation indexes its 0–255 fuel vector before checking definition, so the
project compares raw C++ results only within that safe range.
[Pinned definition query](https://github.com/firelab/behave/blob/f3b2943e69abca942e795c5b1b45276f6338abb5/src/behave/fuelModels.cpp#L863) ·
[Pinned Surface calculation](https://github.com/firelab/behave/blob/f3b2943e69abca942e795c5b1b45276f6338abb5/src/behave/surface.cpp#L97)

Calculations use documented base units and `f64` physical values. The `units`
module supplies typed conversion functions. Codes and flags retain integral
and boolean types, and missing physical values use NaN with output-specific
dependency rules. The Python binding handles dtype widening and mask conversion
before calling the core.

## Effects and utility calculations

`BehaveRun` provides eleven calculation routes, including Surface, Crown,
scorch height, mortality, and spotting. Stateful helpers follow IEEE NaN and
infinity behavior for numeric domain results. Structural shape, control, and
allocation errors are checked before calculation.

```rust
use behave_fire::{BehaveRun, FuelModels};

let model = BehaveRun::new(FuelModels::default());
let scorch_ft = BehaveRun::calculate_scorch_height(100.0, 5.0, 77.0);
let mortality = model.calculate_crown_scorch_mortality(
    scorch_ft, 80.0, 0.5, 12.0, 1,
);
assert!((0.0..=1.0).contains(&mortality.probability_mortality));
```

Lightning ignition remains available as a deprecated compatibility calculation.

## Prepared physics and Crown stages

`PreparedFuels` snapshots the registry into immutable heap-backed numerical rows.
SAVR terms are prepared for every row; static fuels also retain fuelbed and
reaction coefficients. Moisture-dependent quantities are still calculated per
cell. Changes to a standalone `PreparedFuel` invalidate cached terms through
bitwise physical-field checks, including signed zero. Dynamic fuels and edited
fuelbeds retain the appropriate uncached calculations.

`CrownPlan::prepare_surface` returns the complete public Surface intermediates.
`CrownPlan::prepare_spread` returns `CrownSpreadResult`, the particle, fuelbed,
reaction, spread, and length-to-width stages consumed by the complete Crown
pipeline. Both retain supplied terrain and overrides; the crowning backsolve
uses its independent flat/default controls.

## Validation and provenance

The project compares scientific calculations with the Python reference and
selected outputs from pinned Behave C++ observations. Coverage and tolerances
vary by calculation. The six Crown fire-type comparisons match exactly. See the
[comparison scope and tolerance policy](https://github.com/gagreene/behave_fire/blob/pre_release/docs/CPP_VALIDATION.md).

The crate embeds 96 fuel records, 24 species records, and 774 fine dead fuel
moisture entries. The packaged fixtures identify the Python reference baseline
`7933789f00470c6bbfbe942dc22bdd7f74e192f9`. The fuel table includes the SCAL14
and SCAL16 load corrections from
[Behave revision 3ca33d5](https://github.com/firelab/behave/blob/3ca33d5b919d4253b411bfb6464b4c872dda6fc9/src/behave/fuelModels.cpp#L461-L472).
Maintainers can check table drift with `python tools/check_rust_tables.py --check`
from the repository root.

## License

Project-owned code is MIT licensed. The crate retains the
`MIT AND BSD-3-Clause` package declaration and historical notices from its
earlier float32 compatibility code. The float64 migration removed the
NumPy-derived exponential implementation and the bundled Intel SVML `atan2`
assembly. The original source revisions and attribution are recorded in
the [crate NOTICE](https://github.com/gagreene/behave_fire/blob/pre_release/rust/crates/behave-fire/NOTICE).
