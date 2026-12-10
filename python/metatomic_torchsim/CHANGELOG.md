# Changelog

All notable changes to metatomic-torchsim are documented here, following the
[keep a changelog](https://keepachangelog.com/en/1.1.0/) format. This project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased](https://github.com/metatensor/metatomic/)

<!-- Possible sections
### Added

### Fixed

### Changed

### Removed
-->

## [Version 0.1.9](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.9) - 2026-12-10

### Fixed

- Read per-system periodic boundary conditions from TorchSim states (`SimState.pbc` of shape `(n_systems, 3)` since [TorchSim/torch-sim#594](https://github.com/TorchSim/torch-sim/pull/594)), so batches mixing bulk, slab and molecular systems use each system's own `pbc`. Cell vectors along non-periodic directions are set to zero, as `System` requires and as `metatomic-ase` already does.
- Requesting stress for a system that is not periodic along all directions now emits the same warning as `metatomic-ase`, and the stress is divided by the volume of the full cell, as in `metatomic-ase`, instead of the zero volume of the `System` cell.

## [Version 0.1.8](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.8) - 2026-12-01

### Fixed

- Systems periodic along some directions only (e.g. slabs) no longer use
  nvalchemi for the neighbor list calculation since they are not supported

### Changed

- Update the `vesin` dependency to `>=0.6.0,<0.7`, matching `metatomic-ase`.
- We now require at least Python 3.11

## [Version 0.1.7](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.7) - 2026-09-04

### Changed

- Update the `vesin` dependency to `>=0.6.0,<0.7`, matching `metatomic-ase`.

## [Version 0.1.6](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.6) - 2026-09-01

### Fixed

- `max_neighbors` in nvalchemi should be per-atom, it was set globally,
  increasing memory usage dramatically.


## [Version 0.1.5](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.5) - 2026-08-09

### Fixed

- Update to nvalchemi 0.4.0, and make sure to pass `max_neighbors` as an
  integer.

## [Version 0.1.4](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.4) - 2026-07-13

### Added

- Added a `neighbor_skin` parameter to `MetatomicModel` to control the skin
  distance used for neighbor list construction.

## [Version 0.1.3](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.3) - 2026-05-13

### Added

- `non_conservative` in `MetatomicModel` now also accepts `"forces"` and
  `"stress"`. `"forces"` reads forces directly from the model while still
  computing stress via autograd; `"stress"` does the reverse.

## [Version 0.1.2](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.2) - 2026-04-22

### Changed

- Removed the upper-version pin on `torch-sim-atomistic` to make updating the
  code in there that re-exports this package easier.

## [Version 0.1.1](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.1) - 2026-04-01

### Fixed

- The `metatomic-torchsim` wheel on PyPI now properly declares dependencies

## [Version 0.1.0](https://github.com/metatensor/metatomic/releases/tag/metatomic-torchsim-v0.1.0) - 2026-03-30

- `metatomic-torchsim` is now a standalone package, containing the TorchSim
  integration for metatomic models.

### Added

- Support for output variants via the `variants` parameter, matching the ASE
  calculator's variant selection
- Non-conservative forces and stresses via `non_conservative=True`, reading
  model outputs directly instead of autograd
- Per-atom energy uncertainty warnings via `uncertainty_threshold`, triggered
  when the model provides `energy_uncertainty` with `per_atom=True`
- `additional_outputs` parameter for requesting arbitrary extra model outputs
