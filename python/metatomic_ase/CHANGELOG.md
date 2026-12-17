# Changelog

All notable changes to metatomic-ase are documented here, following the
[keep a changelog](https://keepachangelog.com/en/1.1.0/) format. This project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/metatensor/metatomic/)

<!-- Possible sections
### Added

### Fixed

### Changed

### Removed
-->

### Added

- `ASEModel` uses any ASE calculator as a metatomic model
- `MetatomicCalculator` runs any `metatomic.BaseModel` (e.g. `NumpyModel`,
  `TorchModel`) through `metatomic.execute_model`, and loads model files with
  `metatomic.load_model`. New `plugin_name`, `model_options` and
  `input_provider` options.

### Changed

- metatomic-ase no longer depends on metatomic-torch or torch.
  `MetatomicCalculator` runs `.pt` files through the legacy plugin, and wraps
  `metatomic.torch.AtomisticModel` objects in `metatomic.torch.LegacyModel`;
  both need metatomic-torch installed.
- `run_model` and `additional_outputs` take `metatomic.Quantity` instead of
  `ModelOutput`, and return `metatensor.TensorMap` instead of
  `metatensor.torch.TensorMap`. `selected_atoms` is a `metatensor.Labels`.
- `MetatomicCalculator.model()` returns the `metatomic.BaseModel` that runs the
  calculations, i.e. the `LegacyModel` wrapping an `AtomisticModel`.
- `check_state` reports a changed input under its quantity name (e.g.
  `spin_multiplicity`) instead of the `atoms.info` key.
- Neighbor lists are always computed on CPU with vesin, then moved to the
  model device.

### Removed

- The `nvalchemi-toolkit-ops` backend for neighbor lists on GPU.

- `SymmetrizedCalculator`, deprecated in 0.1.5. Wrap the model with
  `metatomic.torch.o3.SymmetrizedModel.wrap` and use `MetatomicCalculator`
  instead.

## [Version 0.1.5](https://github.com/metatensor/metatomic/releases/tag/metatomic-ase-v0.1.5) - 2026-12-01

### Fixed

- Systems periodic along some directions only (e.g. slabs) no longer use nvalchemi for the neighbor list calculation since they are not supported

### Changed

- We now require at least Python 3.11
- `MetatomicCalculator` computes forces and stress from the explicit
  `"positions"` and `"strain"` gradients of the energy when the model declares
  them, and with a backward pass otherwise.

### Deprecated

- `SymmetrizedCalculator` is deprecated. Wrap the model with
  `metatomic.torch.o3.SymmetrizedModel.wrap` and use `MetatomicCalculator`
  instead.

### Fixed

- `MetatomicCalculator.compute_energy` now attaches the inputs requested by the
  model (for example per-system ``charge`` and ``spin_multiplicity``), matching
  ``calculate()``. If a requested input cannot be built from the ASE atoms, it
  raises instead of silently using the model's default.

## [Version 0.1.4](https://github.com/metatensor/metatomic/releases/tag/metatomic-ase-v0.1.4) - 2026-09-01

### Fixed

- `max_neighbors` in nvalchemi should be per-atom, it was set globally,
  increasing memory usage dramatically.

## [Version 0.1.3](https://github.com/metatensor/metatomic/releases/tag/metatomic-ase-v0.1.3) - 2026-08-09

### Fixed

- Update to nvalchemi 0.4.0, and make sure to pass `max_neighbors` as an
  integer.

## [Version 0.1.2](https://github.com/metatensor/metatomic/releases/tag/metatomic-ase-v0.1.2) - 2026-07-13

### Added

- Added a `neighbor_skin` parameter to `MetatomicCalculator` to control the skin
  distance used for neighbor list construction.

## [Version 0.1.1](https://github.com/metatensor/metatomic/releases/tag/metatomic-ase-v0.1.1) - 2026-05-13

### Added

- `non_conservative` in `MetatomicCalculator` now also accepts `"forces"` and
  `"stress"`. `"forces"` reads forces directly from the model while still
  computing stress via autograd; `"stress"` does the reverse.

## [Version 0.1.0](https://github.com/metatensor/metatomic/releases/tag/metatomic-ase-v0.1.0) - 2026-03-25

- `metatomic-ase` is now a standalone package, containing the ASE integration
  for metatomic models.
