import os
import pathlib
import sys
import warnings

import ase
import numpy as np
import vesin
from ase.calculators.calculator import (
    Calculator,
    InputError,
    PropertyNotImplementedError,
)
from metatensor import Labels, TensorBlock, TensorMap

from metatomic import (
    BaseModel,
    Quantity,
    System,
    execute_model,
    load_model,
    unit_conversion_factor,
)

from ._inputs import (
    PER_ATOM_QUANTITIES,
    PER_SYSTEM_QUANTITIES,
    _full_3x3_to_voigt_6_stress,
)


def _numpy_array(array):
    if hasattr(array, "detach"):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _numpy_block(block):
    result = TensorBlock(
        _numpy_array(block.values),
        block.samples.to(device="cpu").to(array_backend="numpy"),
        [c.to(device="cpu").to(array_backend="numpy") for c in block.components],
        block.properties.to(device="cpu").to(array_backend="numpy"),
    )
    for parameter, gradient in block.gradients():
        result.add_gradient(parameter, _numpy_block(gradient))
    return result


def _numpy(tensor):
    # Convert blocks separately: older metatensor releases return None for an
    # empty info value, which TensorMap.to() cannot copy, and blocks returned
    # through C may pair torch values with numpy labels on CPU.
    result = TensorMap(
        tensor.keys.to(device="cpu").to(array_backend="numpy"),
        [_numpy_block(block) for block in tensor.blocks()],
    )
    for key, value in tensor.info().items():
        result.set_info(key, value or "")
    return result


def _unique(entries, key):
    # Keep the first entry per key, in order. The native API rejects a custom
    # data name or a pair list that the system already has.
    unique = {}
    for entry in entries:
        unique.setdefault(key(entry), entry)
    return list(unique.values())


def _legacy_model(model):
    """Wrap a ``metatomic.torch.AtomisticModel`` with ``LegacyModel``, or return None.

    An ``AtomisticModel`` can only exist if ``metatomic_torch`` was already imported,
    so this does not import torch for other models.
    """
    metatomic_torch = sys.modules.get("metatomic_torch")
    if metatomic_torch is None:
        return None
    from metatomic_torch._legacy._model import is_atomistic_model

    if is_atomistic_model(model):
        return metatomic_torch.LegacyModel(model)
    return None


class MetatomicCalculator(Calculator):
    """
    The :py:class:`MetatomicCalculator` class implements ASE's
    :py:class:`ase.calculators.calculator.Calculator` API using metatomic models to
    compute energy, forces and any other supported property.

    The model is any :py:class:`metatomic.BaseModel` (for example
    :py:class:`metatomic.NumpyModel` or :py:class:`metatomic.TorchModel`), or a path
    loaded with :py:func:`metatomic.load_model`. Models exported with
    ``metatomic.torch`` (``.pt`` files) load through the legacy plugin; a Python
    :py:class:`metatomic_torch.AtomisticModel` is wrapped in
    :py:class:`metatomic_torch.LegacyModel`. Systems and results use ASE units
    (angstrom and eV).

    Neighbor lists are computed using the `vesin
    <https://luthaf.fr/vesin/latest/index.html>`_ neighbor list library.

    The calculator also supports the computation of additional properties beyond energy,
    forces and stress, as long as they are supported by the underlying model. You can
    either use the ``additional_outputs`` argument to the constructor (the additional
    outputs will be stored in the :py:attr:`additional_outputs` attribute), or call
    :py:meth:`run_model` directly with the desired outputs.

    The calculator can provide the following additional standard quantities as inputs to
    the model:

    - **per-atom**: :ref:`momentum <momentum-quantity>`, :ref:`velocity
      <velocity-quantity>`, :ref:`charge <charge-quantity>`, :ref:`mass
      <mass-quantity>`;
    - **per-system**: :ref:`charge <charge-quantity>` (read from
      ``atoms.info["charge"]``, defaults to 0), :ref:`spin_multiplicity
      <spin-multiplicity-quantity>` (read from ``atoms.info["spin_multiplicity"]`` if
      present, ``atoms.info["spin"]`` otherwise, defaults to 1);

    As well as the following ASE-specific quantities:

    - **per-atom**: ``ase::initial_magmoms``, ``ase::initial_charges``, and
      ``ase::tags``; corresponding to the outputs of
      :py:meth:`ase.Atoms.get_initial_magnetic_moments`,
      :py:meth:`ase.Atoms.get_initial_charges`, and :py:meth:`ase.Atoms.get_tags`
      respectively. Model can also request data from :py:attr:`ase.Atoms.arrays` with
      the ``ase::arrays::`` prefix (e.g. ``ase::arrays::foo`` will request the ``foo``
      array from ``ase.Atoms.arrays``).
    - **per-system**: Model can request data from :py:attr:`ase.Atoms.info` with the
      ``ase::info::`` prefix (e.g. ``ase::info::foo`` will request the ``foo`` entry
      from ``ase.Atoms.info``).

    Other inputs can be given with ``input_provider``.
    """

    def __init__(
        self,
        model,
        *,
        additional_outputs=None,
        plugin_name=None,
        model_options=None,
        extensions_directory=None,
        input_provider=None,
        check_consistency=False,
        device=None,
        variants=None,
        non_conservative=False,
        do_gradients_with_energy=True,
        uncertainty_threshold=0.1,
        neighbor_skin=2.0,
    ):
        """
        :param model: model to use for the calculation: a
            :py:class:`metatomic.BaseModel`, a path to a model file, or a
            :py:class:`metatomic_torch.AtomisticModel`.
        :param additional_outputs: dictionary mapping names to
            :py:class:`metatomic.Quantity` of additional outputs to be computed by
            the model. These outputs will always be computed whenever the
            :py:meth:`calculate` function is called (e.g. by
            :py:meth:`ase.Atoms.get_potential_energy`,
            :py:meth:`ase.optimize.optimize.Dynamics.run`, *etc.*) and stored in the
            :py:attr:`additional_outputs` attribute under the same names. If you want
            more control over when and how to compute specific outputs, you should use
            :py:meth:`run_model` instead.
        :param plugin_name: name of the plugin used to load a model from a path. By
            default, :py:func:`metatomic.load_model` picks the plugin.
        :param model_options: options given to :py:func:`metatomic.load_model` when
            loading a model from a path.
        :param extensions_directory: if the model uses TorchScript extensions, load
            them from this directory. This is the ``extensions_directory`` option of
            the legacy plugin.
        :param input_provider: function called as ``input_provider(atoms, quantity)``
            for each input requested by the model. It can return a
            :py:class:`metatensor.TensorMap` for this input, or ``None`` to use the
            inputs built from the ASE atoms (see above).
        :param check_consistency: should we check the model for consistency when
            running, defaults to False.
        :param device: device to use for the calculation. If ``None``, we will try
            the options in the model's ``supported_devices`` in order.
        :param variants: dictionary mapping output names to a variant that should be
            used for the calculations (e.g. ``{"energy": "PBE"}``). If ``"energy"`` is
            set to a variant also the uncertainty and non conservative outputs will be
            taken from this variant. This behaviour can be overriden by setting the
            corresponding keys explicitly to another value (e.g.
            ``{"energy_uncertainty": "r2scan"}``).
        :param non_conservative: controls which outputs are obtained directly from the
            model rather than from the gradients of the energy. Accepted values are:

            - ``False`` (default): conservative mode; forces and stress are both derived
              from the gradient of the energy.
            - ``True``: both forces and stress are read directly from the model's
              ``non_conservative_force`` and ``non_conservative_stress`` outputs.
            - ``"forces"``: forces come from the model's ``non_conservative_force``
              output; stress is still obtained from the energy gradient.
            - ``"stress"``: stress comes from the model's ``non_conservative_stress``
              output; forces are still obtained from the energy gradient.

            Using any value other than ``False`` can afford a speed-up, potentially at
            the expense of physical correctness (especially in molecular dynamics
            simulations).
        :param do_gradients_with_energy: if ``True``, this calculator will always
            compute the energy gradients (forces and stress) when the energy is
            requested (e.g. through ``atoms.get_potential_energy()``). Because the
            results of a calculation are cached by ASE, this means future calls to
            ``atom.get_forces()`` will return immediately, without needing to execute
            the model again. If you are mainly interested in the energy, you can set
            this to ``False`` and enjoy a faster model. Forces will still be calculated
            if requested with ``atoms.get_forces()``.
        :param uncertainty_threshold: threshold for the atomic energy uncertainty in eV.
            This will only be used if the model supports atomic uncertainty estimation
            (https://pubs.acs.org/doi/full/10.1021/acs.jctc.3c00704). Set this to
            ``None`` to disable uncertainty quantification even if the model supports
            it.
        :param neighbor_skin: skin distance in Å for the Verlet list in the neighbor
            list calculation. By setting this parameter, you are extending the cutoff
            radius of the neighbor list calculation by `neighbor_skin` Å. The extended
            cutoff helps reduce the frequency of neighbor list updates, because when the
            maximun atomic displacement is smaller than :math:`(r_{skin} / 2)`, the
            neighbor list can still ensure that all neighbors within
            :math:`(r_{cutoff})` are included. The default value is 2.0 Å.
        """
        super().__init__()
        if non_conservative not in (True, False, "forces", "stress"):
            raise ValueError(
                "non_conservative must be one of [True, False, 'forces', 'stress'], "
                f"got {non_conservative!r}"
            )
        if neighbor_skin < 0:
            raise ValueError("neighbor_skin must be non-negative")
        if uncertainty_threshold is not None and uncertainty_threshold <= 0:
            raise ValueError(
                f"`uncertainty_threshold` is {uncertainty_threshold} but must be "
                "positive"
            )
        variants = variants or {}
        nc_variants = [
            variants[name]
            for name in ("non_conservative_force", "non_conservative_stress")
            if name in variants
        ]
        if len(nc_variants) == 2 and (nc_variants[0] is None) != (
            nc_variants[1] is None
        ):
            raise ValueError(
                "if both 'non_conservative_stress' and 'non_conservative_force' are "
                "present in `variants`, they must either be both `None` or both not "
                "`None`."
            )
        self.parameters = dict(
            plugin_name=plugin_name,
            model_options=model_options,
            check_consistency=check_consistency,
            device=str(device) if device is not None else None,
            variants=variants,
            non_conservative=non_conservative,
            do_gradients_with_energy=do_gradients_with_energy,
            uncertainty_threshold=uncertainty_threshold,
            neighbor_skin=neighbor_skin,
        )
        if extensions_directory is not None:
            model_options = {
                **(model_options or {}),
                "extensions_directory": os.fspath(extensions_directory),
            }
            self.parameters["model_options"] = model_options
        if isinstance(model, (str, bytes, pathlib.PurePath)):
            source = os.fsdecode(model)
            if not os.path.exists(source):
                raise InputError(f"given model path '{source}' does not exist")
            model = load_model(source, options=model_options, plugin_name=plugin_name)
            self.parameters["model"] = source
        elif not isinstance(model, BaseModel):
            legacy = _legacy_model(model)
            if legacy is None:
                raise TypeError(
                    f"unknown type for model: {type(model)}, expected a "
                    "metatomic.BaseModel or a path"
                )
            model = legacy
        self._model = model
        self._capabilities = model.capabilities()
        self._dtype = np.dtype(self._capabilities.dtype)
        self._device = self._select_device(device)
        self._input_provider = input_provider
        self._nc_forces = non_conservative in (True, "forces")
        self._nc_stress = non_conservative in (True, "stress")
        self._variants = variants
        self._additional_output_requests = {
            alias: Quantity.from_dict(q) if isinstance(q, dict) else q
            for alias, q in (additional_outputs or {}).items()
        }
        for alias, q in self._additional_output_requests.items():
            if not isinstance(alias, str) or not isinstance(q, Quantity):
                raise TypeError(
                    "additional_outputs must map aliases to Quantity objects"
                )
        self.parameters["additional_outputs"] = {
            alias: q.to_dict() for alias, q in self._additional_output_requests.items()
        }
        self._neighbors = {}
        self.additional_outputs = {}
        # Extra inputs can depend on the request. Track their actual values for
        # the cached calculation, including callback-provided and pair inputs.
        self._cached_inputs = []
        self.implemented_properties = ["energy", "energies", "forces", "stress"]

    def _select_device(self, requested):
        torch = sys.modules.get("torch")
        supported = self._capabilities.supported_devices
        candidates = [str(requested)] if requested is not None else supported
        for candidate in candidates:
            kind = candidate.split(":")[0]
            kind = {"mps": "metal"}.get(kind, kind)
            if kind not in supported:
                continue
            if kind != "cpu":
                try:
                    import torch
                except ImportError:
                    continue
                if kind == "cuda" and not torch.cuda.is_available():
                    continue
                if kind == "metal" and not torch.backends.mps.is_available():
                    continue
            device = candidate.replace("metal", "mps")
            if torch is not None and isinstance(self._model, torch.nn.Module):
                self._model.to(device=device)
            return device
        raise ValueError(
            f"no available device among {candidates}, model supports {supported}"
        )

    @classmethod
    def fromdict(cls, data):
        return cls(**data)

    def _get_name(self):
        return "metatomiccalculator"

    def model(self):
        """Get the underlying :py:class:`metatomic.BaseModel`."""
        return self._model

    def metadata(self):
        """Get the metadata of the underlying model."""
        return self._model.metadata()

    def todict(self):
        if "model" not in self.parameters or self._input_provider is not None:
            raise RuntimeError(
                "can not save metatensor model in ASE `todict`, please initialize "
                "`MetatomicCalculator` with a path to a saved model file (and no "
                "`input_provider`) if you need to use `todict`"
            )
        return dict(self.parameters)

    def _pick(self, name, sample_kind, required=True, raise_if_explicit=True):
        # `variants` is keyed by output name, and an entry for `energy` also
        # applies to the quantities derived from it, such as
        # `energy_uncertainty`.
        explicit = name in self._variants
        variant = self._variants.get(name, self._variants.get("energy"))
        candidates = [
            q
            for q in self._capabilities.outputs
            if q.sample_kind == sample_kind and q.name.split("/")[0] == name
        ]
        target = name if variant is None else f"{name}/{variant}"
        matches = [q for q in candidates if q.name == target]
        if matches:
            return matches[0]
        if not explicit and name == "energy_uncertainty":
            # the variant came from `energy`; a model can declare a variant of
            # the energy and a single un-qualified `energy_uncertainty`
            plain = [q for q in candidates if q.name == name]
            if plain:
                return plain[0]
        if variant is None and len(candidates) == 1:
            return candidates[0]
        # a variant asked for by name that the model does not declare is an
        # error even for optional outputs: staying silent hides the typo, and
        # turns off whatever the output was requested for
        if required or (raise_if_explicit and explicit and candidates):
            raise PropertyNotImplementedError(
                f"model does not unambiguously support {target!r} "
                f"with {sample_kind!r} samples"
            )
        return None

    def _arrays(self, array):
        array = np.ascontiguousarray(array)
        if self._device == "cpu":
            return array
        import torch

        return torch.as_tensor(array, device=self._device)

    def _input(self, atoms, quantity):
        if self._input_provider is not None:
            value = self._input_provider(atoms, quantity)
            if value is not None:
                if not isinstance(value, TensorMap):
                    raise TypeError(
                        "input_provider must return a Core TensorMap or None"
                    )
                # `System.add_custom_data` takes ownership of what it is given,
                # so a provider that caches its result, or one answering for a
                # batch, would hand out a released TensorMap the second time
                return value.copy()
        name = quantity.name
        if quantity.sample_kind == "atom":
            standard = PER_ATOM_QUANTITIES
            prefix, source = "ase::arrays::", atoms.arrays
            samples = Labels(
                ["system", "atom"],
                np.column_stack(
                    [np.zeros(len(atoms), dtype=np.int32), np.arange(len(atoms))]
                ),
            )
        elif quantity.sample_kind == "system":
            standard = PER_SYSTEM_QUANTITIES
            prefix, source = "ase::info::", atoms.info
            samples = Labels("system", np.zeros((1, 1), dtype=np.int32))
        else:
            raise ValueError(
                f"input_provider is required for {name!r} ({quantity.sample_kind})"
            )
        if name.startswith(prefix):
            key = name[len(prefix) :]
            if key not in source:
                raise ValueError(f"model requested missing ASE input {name!r}")
            values = source[key]
            if quantity.sample_kind == "system":
                values = [values]
            unit, property_name = "", "_"
        elif name in standard:
            info = standard[name]
            values = info["getter"](atoms)
            unit, property_name = info["unit"], info["properties_name"]
        else:
            raise ValueError(
                f"The model requested {name!r}, which is not available in `ase`."
            )
        values = np.asarray(values, dtype=self._dtype)
        if values.shape not in ((len(samples),), (len(samples), 3)):
            raise ValueError(f"unexpected shape {values.shape} for input {name!r}")
        components = [] if values.ndim == 1 else [Labels.range("xyz", 3)]
        block = TensorBlock(
            values[..., None],
            samples,
            components,
            Labels.range(property_name, 1),
        )
        tensor = TensorMap(Labels.range("_", 1), [block])
        if self._device != "cpu":
            tensor = tensor.to(device=self._device, array_backend="torch")
        if unit:
            # an empty info value reads back as None, which `TensorMap.to` rejects
            tensor.set_info("unit", unit)
        return tensor

    def _systems(self, atoms_list, requests):
        # both come from model-author code as plain lists, so a model that
        # answers with one entry per requested output repeats them as soon as
        # two outputs are asked for together
        inputs = _unique(self._model.requested_inputs(requests), lambda q: q.name)
        pair_lists = _unique(
            self._model.requested_pair_lists(requests),
            lambda options: (options.cutoff, options.full_list, options.strict),
        )
        factor = unit_conversion_factor(self._capabilities.length_unit, "angstrom")
        systems = []
        for atoms in atoms_list:
            cell = np.array(atoms.cell.array, dtype=self._dtype, copy=True)
            cell[~atoms.pbc] = 0
            system = System(
                self._arrays(atoms.numbers.astype(np.int32)),
                self._arrays(atoms.positions.astype(self._dtype)),
                self._arrays(cell),
                self._arrays(atoms.pbc),
                length_unit="angstrom",
            )
            for options in pair_lists:
                cutoff = options.cutoff * factor
                key = (cutoff, options.full_list, options.strict)
                if key not in self._neighbors:
                    self._neighbors[key] = vesin.NeighborList(
                        cutoff=cutoff,
                        full_list=options.full_list,
                        skin=self.parameters["neighbor_skin"],
                    )
                i, j, shifts, vectors = self._neighbors[key].compute(
                    points=atoms.positions,
                    box=cell.astype(np.float64),
                    periodic=atoms.pbc,
                    quantities="ijSD",
                    copy=True,
                )
                pairs = TensorBlock(
                    vectors.astype(self._dtype).reshape(-1, 3, 1),
                    Labels(
                        [
                            "first_atom",
                            "second_atom",
                            "cell_shift_a",
                            "cell_shift_b",
                            "cell_shift_c",
                        ],
                        np.column_stack([i, j, shifts]).astype(np.int32),
                    ),
                    [Labels.range("xyz", 3)],
                    Labels.range("distance", 1),
                )
                if self._device != "cpu":
                    pairs = pairs.to(device=self._device, array_backend="torch")
                system.add_pairs(options, pairs)
            for q in inputs:
                system.add_custom_data(q.name, self._input(atoms, q))
            systems.append(system)
        return systems, inputs

    def run_model(self, atoms, outputs, selected_atoms=None):
        """Return Core TensorMaps in request order (or by alias for a mapping)."""
        aliases = list(outputs) if isinstance(outputs, dict) else None
        requests = list(outputs.values()) if aliases is not None else list(outputs)
        atoms_list = [atoms] if isinstance(atoms, ase.Atoms) else list(atoms)
        systems, _ = self._systems(atoms_list, requests)
        results = execute_model(
            self._model,
            systems,
            requests,
            selected_atoms=selected_atoms,
            check_consistency=self.parameters["check_consistency"],
        )
        return (
            dict(zip(aliases, results, strict=True)) if aliases is not None else results
        )

    def _requests(
        self, properties, opportunistic_forces=False, opportunistic_stress=False
    ):
        unknown = set(properties) - set(self.implemented_properties)
        if unknown:
            raise PropertyNotImplementedError(
                f"unsupported ASE properties: {sorted(unknown)}"
            )
        requests = {}
        need_forces = "forces" in properties
        need_stress = "stress" in properties
        need_energy = bool(set(properties) & {"energy", "energies"})
        need_energy |= need_forces and not self._nc_forces
        need_energy |= need_stress and not self._nc_stress
        if need_energy:
            if not self._has_energy():
                raise PropertyNotImplementedError(
                    "This calculator does not support energy-related properties "
                    "(energy, energies, forces, stress) because the underlying model "
                    "does not have an energy output"
                )
            declared = self._pick(
                "energy", "system", required=False, raise_if_explicit=False
            )
            if declared is None:
                declared = self._pick("energy", "atom")
            gradients = []
            for gradient, needed, nc, opportunistic in [
                ("positions", need_forces, self._nc_forces, opportunistic_forces),
                ("strain", need_stress, self._nc_stress, opportunistic_stress),
            ]:
                if not nc and (needed or opportunistic):
                    if gradient in declared.gradients:
                        gradients.append(gradient)
                    elif needed:
                        raise PropertyNotImplementedError(
                            f"model does not support {gradient} gradients"
                        )
            requests["energy"] = Quantity(
                name=declared.name,
                unit="eV",
                sample_kind=declared.sample_kind,
                gradients=gradients,
            )
        if "energies" in properties:
            declared = self._pick("energy", "atom")
            requests["energies"] = Quantity(
                name=declared.name, unit="eV", sample_kind="atom"
            )
        for name, kind, unit, needed, alias in [
            (
                "non_conservative_force",
                "atom",
                "eV/angstrom",
                self._nc_forces and (need_forces or opportunistic_forces),
                "forces",
            ),
            (
                "non_conservative_stress",
                "system",
                "eV/angstrom^3",
                self._nc_stress and (need_stress or opportunistic_stress),
                "stress",
            ),
        ]:
            if needed:
                declared = self._pick(name, kind)
                requests[alias] = Quantity(
                    name=declared.name, unit=unit, sample_kind=kind
                )
        return requests

    def _has_energy(self):
        return any(q.name.split("/")[0] == "energy" for q in self._capabilities.outputs)

    @staticmethod
    def _per_atom(block, atoms_list, sign=1):
        values = np.asarray(block.values)[..., 0] * sign
        result = [np.zeros((len(atoms), *values.shape[1:])) for atoms in atoms_list]
        for i, array in enumerate(result):
            mask = block.samples.column("system") == i
            np.add.at(array, block.samples.column("atom")[mask], values[mask])
        return result

    def _results(self, predictions, atoms_list):
        results = {}
        if "energy" in predictions:
            block = _numpy(predictions["energy"]).block()
            energy = np.zeros(len(atoms_list))
            np.add.at(energy, block.samples.column("system"), block.values[:, 0])
            results["energy"] = energy.tolist()
            if "positions" in block.gradients_list():
                results["forces"] = self._per_atom(
                    block.gradient("positions"), atoms_list, -1
                )
            if "strain" in block.gradients_list():
                gradient = block.gradient("strain")
                stresses = np.zeros((len(atoms_list), 3, 3))
                # Strain gradients refer to the parent energy samples.
                systems = block.samples.column("system")[
                    gradient.samples.column("sample")
                ]
                np.add.at(stresses, systems, gradient.values[..., 0])
                if all(atoms.cell.volume > 0 for atoms in atoms_list):
                    results["stress"] = [
                        s / a.cell.volume
                        for s, a in zip(stresses, atoms_list, strict=True)
                    ]
        if "energies" in predictions:
            results["energies"] = self._per_atom(
                _numpy(predictions["energies"]).block(), atoms_list
            )
        if "forces" in predictions:
            forces = self._per_atom(_numpy(predictions["forces"]).block(), atoms_list)
            results["forces"] = [f - f.mean(axis=0, keepdims=True) for f in forces]
        if "stress" in predictions:
            block = _numpy(predictions["stress"]).block()
            stresses = np.zeros((len(atoms_list), 3, 3))
            np.add.at(stresses, block.samples.column("system"), block.values[..., 0])
            results["stress"] = list(stresses)
        return results

    def calculate(self, atoms, properties, system_changes):
        super().calculate(atoms, properties, system_changes)
        if "stress" in properties:
            if atoms.cell.volume == 0:
                raise PropertyNotImplementedError(
                    "stress requires a non-zero cell volume"
                )
            if not atoms.pbc.all():
                warnings.warn(
                    "stress requested for a system not periodic in all directions",
                    stacklevel=2,
                )
        # Gradients come from one backward pass, so take the other one while we
        # are there, as the legacy backend does: a `get_forces()` on a periodic
        # system would otherwise be followed by a second forward and backward
        # for `get_stress()`. Gate opportunistic stress on full periodicity and
        # non-zero volume so non-periodic structures do not silently cache a
        # stress or bypass the zero-volume error / non-periodic warning.
        do_opportunistic = self.parameters["do_gradients_with_energy"]
        has_energy = bool(set(properties) & {"energy", "energies"})
        opportunistic_forces = do_opportunistic and (
            has_energy or "stress" in properties
        )
        opportunistic_stress = (
            do_opportunistic
            and atoms.pbc.all()
            and atoms.cell.volume > 0
            and (has_energy or "forces" in properties)
        )
        requests = self._requests(
            properties,
            opportunistic_forces=opportunistic_forces,
            opportunistic_stress=opportunistic_stress,
        )
        if (
            "energy" in requests
            and self.parameters["uncertainty_threshold"] is not None
        ):
            uq = self._pick("energy_uncertainty", "atom", required=False)
            if uq is not None:
                requests["uncertainty"] = Quantity(
                    name=uq.name, unit="eV", sample_kind="atom"
                )
        all_requests = list(requests.values()) + list(
            self._additional_output_requests.values()
        )
        systems, inputs = self._systems([atoms], all_requests)
        tensors = execute_model(
            self._model,
            systems,
            all_requests,
            check_consistency=self.parameters["check_consistency"],
        )
        predictions = dict(zip(requests, tensors[: len(requests)], strict=True))
        results = self._results(predictions, [atoms])
        self.results = {name: values[0] for name, values in results.items()}
        if "stress" in self.results:
            self.results["stress"] = _full_3x3_to_voigt_6_stress(self.results["stress"])
        self.additional_outputs = dict(
            zip(self._additional_output_requests, tensors[len(requests) :], strict=True)
        )
        self._cached_inputs = [
            (q, _numpy(systems[0].custom_data(q.name)).copy()) for q in inputs
        ]
        if "uncertainty" in predictions:
            values = self._per_atom(
                _numpy(predictions["uncertainty"]).block(), [atoms]
            )[0]
            threshold = self.parameters["uncertainty_threshold"]
            if np.any(values > threshold):
                warnings.warn(
                    "Some of the atomic energy uncertainties are larger than the "
                    f"threshold of {threshold} eV. The prediction is above the "
                    f"threshold for atoms {np.where(values > threshold)[0]}.",
                    stacklevel=2,
                )

    def reset(self):
        super().reset()
        self._cached_inputs = []

    def check_state(self, atoms, tol=1e-15):
        import metatensor

        changes = super().check_state(atoms, tol)
        if self.atoms is None or changes:
            return changes
        for quantity, old in self._cached_inputs:
            try:
                new = _numpy(self._input(atoms, quantity))
            except Exception:
                changes.append(quantity.name)
                continue
            if old.info() != new.info() or not metatensor.equal(old, new):
                changes.append(quantity.name)
        return changes

    def compute_energy(
        self, atoms, compute_forces_and_stresses=False, *, per_atom=False
    ):
        if not self._has_energy():
            raise ValueError(
                "This calculator does not support energy computation because the "
                "underlying model does not have an energy output"
            )
        single = isinstance(atoms, ase.Atoms)
        atoms_list = [atoms] if single else list(atoms)
        if not atoms_list:
            empty = {"energy": []}
            if per_atom:
                empty["energies"] = []
            if compute_forces_and_stresses:
                empty["forces"] = []
                empty["stress"] = []
            return empty
        properties = ["energy"] + (["energies"] if per_atom else [])
        if compute_forces_and_stresses:
            properties.append("forces")
            if all(a.pbc.all() for a in atoms_list):
                properties.append("stress")
        requests = self._requests(properties)
        predictions = self.run_model(atoms_list, requests)
        results = self._results(predictions, atoms_list)
        return {k: v[0] for k, v in results.items()} if single else results
