# `metatomic.LegacyModel` is part of metatomic-core, but it wraps metatomic-torch
# models. The tests are here since the metatomic-core tests in tox run without
# metatomic-torch installed

import math
from typing import Dict, List, Optional

import metatensor as mts
import numpy as np
import pytest
import torch
import vesin
from metatensor.torch import Labels, TensorBlock, TensorMap

import metatomic
from metatomic import LegacyModel, MetatomicError, Quantity, execute_model
from metatomic.torch import (
    AtomisticModel,
    LegacyModelCapabilities,
    ModelEvaluationOptions,
    ModelMetadata,
    ModelOutput,
    PairListOptions,
    System,
    unit_conversion_factor,
)
from metatomic.torch.utils import legacy_plugin_path

from ._tests_utils import can_use_mps_backend, torchscript_warning


DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")

if can_use_mps_backend():
    DEVICES.append("mps")

CUTOFF = 3.5
# spring constant of HarmonicPairs, in eV/A^2
K = 2.0
PAIRS = metatomic.PairListOptions(cutoff=CUTOFF, full_list=False, strict=True)


class HarmonicPairs(torch.nn.Module):
    """E_i = k/4 * sum_j |r_ij|^2, over the pairs i-j in a half neighbor list"""

    def __init__(self, k: float, cutoff: float):
        super().__init__()
        self.k = k
        # same pairs as PAIRS, but AtomisticModel needs a
        # metatomic.torch.PairListOptions, and the cutoff is in the model length
        # unit (Bohr in test_units)
        self.options = PairListOptions(cutoff=cutoff, full_list=False, strict=True)

    def requested_neighbor_lists(self) -> List[PairListOptions]:
        return [self.options]

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        device = systems[0].device
        samples: List[torch.Tensor] = []
        energies: List[torch.Tensor] = []
        for i, system in enumerate(systems):
            pairs = system.pairs(self.options)
            half = 0.25 * self.k * (pairs.values**2).sum(dim=(1, 2))
            energy = torch.zeros(len(system), dtype=half.dtype, device=half.device)
            for column in ["first_atom", "second_atom"]:
                energy = energy.index_add(0, pairs.samples.column(column), half)

            atoms = torch.arange(len(system), device=half.device)
            if selected_atoms is not None:
                selected = selected_atoms.values
                atoms = selected[selected[:, 0] == i][:, 1]

            samples.append(torch.stack([torch.full_like(atoms, i), atoms], dim=1))
            energies.append(energy[atoms])

        # `Labels.range` can not be used in models saved with TorchScript
        zero = torch.tensor([[0]], device=device)
        if outputs["energy"].sample_kind == "atom":
            values = torch.cat(energies).reshape(-1, 1)
            labels = Labels(["system", "atom"], torch.cat(samples))
        else:
            values = torch.stack([e.sum() for e in energies]).reshape(-1, 1)
            labels = Labels(
                "system", torch.arange(len(systems), device=device).reshape(-1, 1)
            )

        block = TensorBlock(
            values=values,
            samples=labels,
            components=[],
            properties=Labels("energy", zero),
        )
        return {"energy": TensorMap(Labels("_", zero), [block])}


def harmonic_pairs_model(length_unit="angstrom", energy_unit="eV", dtype="float64"):
    length = unit_conversion_factor("angstrom", length_unit)
    energy = unit_conversion_factor("eV", energy_unit)
    capabilities = LegacyModelCapabilities(
        outputs={"energy": ModelOutput(unit=energy_unit, sample_kind="atom")},
        atomic_types=[1],
        interaction_range=CUTOFF * length,
        length_unit=length_unit,
        supported_devices=["cpu", "cuda", "mps"],
        dtype=dtype,
    )
    module = HarmonicPairs(K * energy / length**2, CUTOFF * length).eval()
    metadata = ModelMetadata(
        name="harmonic pairs",
        authors=["metatomic developers"],
        references={"implementation": ["https://github.com/metatensor/metatomic"]},
    )
    return AtomisticModel(module, metadata, capabilities)


def reference(system):
    """
    Per-atom energies of HarmonicPairs, and gradients of the total energy with
    respect to positions and strain, computed with numpy.
    """
    pairs = system.pairs(PAIRS)
    first = pairs.samples.column("first_atom")
    second = pairs.samples.column("second_atom")
    # r_ij = r_second - r_first + cell shift
    vectors = np.asarray(pairs.values).reshape(-1, 3)

    energies = np.zeros(len(system.types))
    half = 0.25 * K * (vectors**2).sum(axis=1)
    np.add.at(energies, first, half)
    np.add.at(energies, second, half)

    positions_gradient = np.zeros((len(energies), 3))
    np.add.at(positions_gradient, first, -K * vectors)
    np.add.at(positions_gradient, second, K * vectors)

    return energies, positions_gradient, K * vectors.T @ vectors


@pytest.fixture(params=["eager", "script"])
def atomistic(request):
    model = harmonic_pairs_model()
    return model if request.param == "eager" else torch.jit.script(model)


@pytest.fixture
def system():
    # a distorted FCC crystal, to avoid symmetry-induced zero gradients
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    offsets = np.array(list(np.ndindex(2, 2, 2)))
    positions = 3.6 * (offsets[:, None, :] + basis).reshape(-1, 3)
    positions += 0.1 * np.sin(np.arange(positions.size).reshape(-1, 3))
    return system_with_pairs(
        np.ones(len(positions)), positions, 7.2 * np.eye(3), [True] * 3, [PAIRS]
    )


def system_with_pairs(
    types,
    positions,
    cell,
    pbc,
    pair_lists: list[metatomic.PairListOptions],
    model_length_unit: str = "angstrom",
) -> metatomic.System:
    """
    Create a system in Angstrom, with the pairs requested by a model working in
    ``model_length_unit`` (the pair lists cutoffs are in the model unit).
    """
    types = np.asarray(types, dtype=np.int32)
    positions = np.asarray(positions)
    cell = np.asarray(cell, dtype=positions.dtype)
    pbc = np.asarray(pbc, dtype=bool)

    factor = unit_conversion_factor(model_length_unit, "angstrom")
    system = metatomic.System(types, positions, cell, pbc, length_unit="angstrom")
    for options in pair_lists:
        i, j, shifts, vectors = vesin.NeighborList(
            cutoff=options.cutoff * factor, full_list=options.full_list
        ).compute(
            points=positions.astype(np.float64),
            box=cell.astype(np.float64),
            periodic=pbc,
            quantities="ijSD",
        )
        samples = np.column_stack([i, j, shifts]).astype(np.int32)
        system.add_pairs(
            options,
            mts.TensorBlock(
                values=vectors.astype(positions.dtype).reshape(-1, 3, 1),
                samples=mts.Labels(
                    [
                        "first_atom",
                        "second_atom",
                        "cell_shift_a",
                        "cell_shift_b",
                        "cell_shift_c",
                    ],
                    samples.reshape(-1, 5),
                ),
                components=[mts.Labels.range("xyz", 3)],
                properties=mts.Labels.range("distance", 1),
            ),
        )
    return system


def test_capabilities(atomistic):
    model = LegacyModel(atomistic)
    capabilities = model.capabilities()
    assert capabilities.length_unit == "angstrom"
    assert capabilities.interaction_range == CUTOFF
    assert capabilities.supported_devices == ["cpu", "cuda", "metal"]
    # the per-atom energy is also declared per-system, and TorchModel can compute
    # the gradients of the latter with autograd
    gradients = {(o.name, o.sample_kind): o.gradients for o in capabilities.outputs}
    assert gradients == {
        ("energy", "atom"): [],
        ("energy", "system"): ["positions", "strain"],
    }
    assert str(model.metadata()) == str(atomistic.metadata())

    request = Quantity(name="energy", unit="eV", sample_kind="system")
    assert model.requested_pair_lists([request]) == [PAIRS]
    assert model.requested_inputs([request]) == []

    atomistic, _ = harmonic_model()
    atomistic._capabilities.interaction_range = math.inf
    assert LegacyModel(atomistic).capabilities().interaction_range == math.inf


class DeprecatedNames(torch.nn.Module):
    """
    Model declaring its outputs under deprecated names, and naming the properties of
    its forces "non_conservative_forces", the deprecated name. The forces are the
    positions, or twice the positions for the "doubled" variant. The value of the
    features is 1 when the model is asked for "feature", and 0 when it is asked for
    "features", so the test can check which name the model was asked for.
    """

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        positions = systems[0].positions
        atoms = torch.arange(len(positions))
        samples = Labels(["system", "atom"], torch.stack([0 * atoms, atoms], dim=1))
        zero = torch.tensor([[0]])

        results: Dict[str, TensorMap] = {}
        for name in outputs:
            if name.startswith("non_conservative_forces"):
                factor = 2.0 if name.endswith("/doubled") else 1.0
                block = TensorBlock(
                    values=factor * positions.reshape(-1, 3, 1),
                    samples=samples,
                    components=[Labels("xyz", torch.tensor([[0], [1], [2]]))],
                    properties=Labels("non_conservative_forces", zero),
                )
            else:
                block = TensorBlock(
                    values=torch.full_like(positions[:, :1], float(name == "feature")),
                    samples=samples,
                    components=[],
                    properties=Labels("feature", zero),
                )
            results[name] = TensorMap(Labels("_", zero), [block])
        return results


def test_deprecated_output_names(capfd, tmp_path):
    torch.set_warn_always(True)
    message = "the 'non_conservative_forces' quantity is deprecated"
    with torchscript_warning(capfd, match=message, printed=True):
        capabilities = LegacyModelCapabilities(
            outputs={
                "non_conservative_forces": ModelOutput(
                    unit="eV/Angstrom", sample_kind="atom", description="forces"
                ),
                "non_conservative_forces/doubled": ModelOutput(
                    unit="eV/Angstrom", sample_kind="atom", description="doubled"
                ),
                # when both names are declared, the current one is used
                "features": ModelOutput(sample_kind="atom"),
                "feature": ModelOutput(sample_kind="atom"),
                "charges": ModelOutput(unit="e", sample_kind="atom"),
            },
            atomic_types=[1],
            interaction_range=0.0,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
        )
    torch.set_warn_always(False)

    module = DeprecatedNames().eval()
    message = "output name is deprecated"
    with pytest.warns(UserWarning, match=message):
        atomistic = AtomisticModel(module, ModelMetadata(), capabilities)

    model = LegacyModel(atomistic)

    # outputs are declared under their current name only, and only the per-atom
    # outputs whose per-system value is their sum are also declared per system
    declared = [
        ("non_conservative_force", "atom"),
        ("non_conservative_force/doubled", "atom"),
        ("feature", "atom"),
        ("charge", "atom"),
        ("charge", "system"),
    ]
    outputs = model.capabilities().outputs
    assert [(output.name, output.sample_kind) for output in outputs] == declared

    # the legacy plugin declares the same outputs
    path = str(tmp_path / "deprecated-names.pt")
    atomistic.save(path)
    metatomic.load_plugin(legacy_plugin_path)
    outputs = metatomic.load_model(path).capabilities().outputs
    assert [(output.name, output.sample_kind) for output in outputs] == declared

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.2, 1.5, 0.3]])
    system = system_with_pairs([1, 1, 1], positions, np.zeros((3, 3)), [False] * 3, [])
    requests = [
        Quantity(name=name, unit=unit, sample_kind="atom")
        for name, unit in [
            ("non_conservative_force", "eV/Angstrom"),
            ("non_conservative_force/doubled", "eV/Angstrom"),
            ("feature", ""),
        ]
    ]
    forces, doubled, feature = execute_model(
        model, [system], requests, check_consistency=True
    )

    for output, factor in [(forces, 1.0), (doubled, 2.0)]:
        assert output.block().properties.names == ["non_conservative_force"]
        np.testing.assert_allclose(
            np.asarray(output.block().values).reshape(-1, 3), factor * positions
        )
    np.testing.assert_array_equal(np.asarray(feature.block().values), 1.0)


def test_energy_and_gradients(atomistic, system):
    second = system_with_pairs(
        system.types,
        1.03 * np.asarray(system.positions),
        1.03 * np.asarray(system.cell),
        system.pbc,
        [PAIRS],
    )
    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    (energy,) = execute_model(
        LegacyModel(atomistic), [system, second], [request], check_consistency=True
    )

    block = energy.block()
    positions_gradient = block.gradient("positions")
    strain_gradient = block.gradient("strain")
    for i, s in enumerate([system, second]):
        energies, expected_positions_gradient, expected_strain_gradient = reference(s)
        np.testing.assert_allclose(block.values[i, 0], energies.sum())

        rows = positions_gradient.samples.column("system") == i
        np.testing.assert_array_equal(
            positions_gradient.samples.column("atom")[rows], np.arange(len(energies))
        )
        np.testing.assert_allclose(
            np.asarray(positions_gradient.values)[rows, :, 0],
            expected_positions_gradient,
        )
        np.testing.assert_allclose(
            strain_gradient.values[i, :, :, 0], expected_strain_gradient
        )


def test_per_atom_and_selected_atoms(atomistic, system):
    """
    With ``metatomic.torch``, outputs declared per-atom could also be requested
    per-system, and the model computed the per-system values. LegacyModel declares
    per-atom energies with both sample kinds, and passes ``sample_kind="system"``
    requests to the legacy module.
    """
    model = LegacyModel(atomistic)
    energies, _, _ = reference(system)

    per_atom = Quantity(name="energy", unit="eV", sample_kind="atom")
    per_system = Quantity(name="energy", unit="eV", sample_kind="system")
    atom, total = execute_model(
        model, [system], [per_atom, per_system], check_consistency=True
    )
    np.testing.assert_array_equal(
        atom.block().samples.column("atom"), np.arange(len(energies))
    )
    np.testing.assert_allclose(atom.block().values[:, 0], energies)
    np.testing.assert_allclose(total.block().values[0, 0], energies.sum())

    selected = mts.Labels(["system", "atom"], np.array([[0, 1], [0, 5]]))
    (atom,) = execute_model(
        model, [system], [per_atom], selected_atoms=selected, check_consistency=True
    )
    np.testing.assert_array_equal(atom.block().samples.values, selected.values)
    np.testing.assert_allclose(atom.block().values[:, 0], energies[[1, 5]])


def test_units(system):
    """
    A model working in Bohr and kJ/mol gives the same results as one working in
    Angstrom and eV: execute_model converts the systems, pair lists and outputs
    (including gradients) between the engine and model units.
    """
    model = LegacyModel(harmonic_pairs_model(length_unit="Bohr", energy_unit="kJ/mol"))
    request = Quantity(
        name="energy",
        unit="kcal/mol",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    converted_pairs = system_with_pairs(
        system.types,
        system.positions,
        system.cell,
        system.pbc,
        model.requested_pair_lists([request]),
        model_length_unit="Bohr",
    )
    (energy,) = execute_model(
        model, [converted_pairs], [request], check_consistency=True
    )

    energies, positions_gradient, strain_gradient = reference(system)
    factor = unit_conversion_factor("eV", "kcal/mol")
    block = energy.block()
    np.testing.assert_allclose(block.values[0, 0], factor * energies.sum())
    np.testing.assert_allclose(
        block.gradient("positions").values[:, :, 0], factor * positions_gradient
    )
    np.testing.assert_allclose(
        block.gradient("strain").values[0, :, :, 0], factor * strain_gradient
    )


@pytest.mark.parametrize("as_string", [False, True])
def test_load(tmp_path, system, as_string):
    path = tmp_path / "harmonic-pairs.pt"
    harmonic_pairs_model().save(str(path))
    model = LegacyModel(str(path) if as_string else path)
    assert model.metadata().name == "harmonic pairs"

    request = Quantity(name="energy", unit="eV", sample_kind="system")
    (energy,) = execute_model(model, [system], [request], check_consistency=True)
    energies, _, _ = reference(system)
    np.testing.assert_allclose(energy.block().values[0, 0], energies.sum())


@pytest.mark.parametrize("device", DEVICES)
def test_device(system, device):
    model = LegacyModel(harmonic_pairs_model(dtype="float32"))

    energies, positions_gradient, strain_gradient = reference(system)

    system.arrays_backend = "torch"
    system = system.to(device=device, dtype=torch.float32)

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    (energy,) = execute_model(model, [system], [request], check_consistency=True)

    block = energy.block()
    assert block.values.device.type == device
    np.testing.assert_allclose(block.values[0, 0].item(), energies.sum(), rtol=1e-5)

    gradient = block.gradient("positions")
    assert gradient.values.device.type == device
    np.testing.assert_allclose(
        gradient.values[:, :, 0].cpu(), positions_gradient, rtol=1e-5, atol=1e-5
    )

    gradient = block.gradient("strain")
    assert gradient.values.device.type == device
    np.testing.assert_allclose(
        gradient.values[0, :, :, 0].cpu(), strain_gradient, rtol=1e-5, atol=1e-4
    )


@pytest.mark.parametrize("device", DEVICES)
def test_set_options_device(system, device):
    class RecordedHarmonicPairs(HarmonicPairs):
        def __init__(self, k: float, cutoff: float):
            super().__init__(k, cutoff)
            self.scale = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.seen_device = None

        def forward(
            self,
            systems: List[System],
            outputs: Dict[str, ModelOutput],
            selected_atoms: Optional[Labels],
        ) -> Dict[str, TensorMap]:
            self.seen_device = systems[0].positions.device.type
            assert self.scale.device == systems[0].positions.device
            result = super().forward(systems, outputs, selected_atoms)
            block = result["energy"].block()
            scaled = TensorBlock(
                values=block.values * self.scale,
                samples=block.samples,
                components=block.components,
                properties=block.properties,
            )
            return {"energy": TensorMap(result["energy"].keys, [scaled])}

    capabilities = LegacyModelCapabilities(
        outputs={"energy": ModelOutput(unit="eV", sample_kind="atom")},
        atomic_types=[1],
        interaction_range=CUTOFF,
        length_unit="angstrom",
        supported_devices=[device],
        dtype="float32",
    )
    module = RecordedHarmonicPairs(K, CUTOFF).eval()
    atomistic = AtomisticModel(module, ModelMetadata(), capabilities)
    model = LegacyModel(atomistic)

    if device != "cpu":
        assert "cpu" not in model.capabilities().supported_devices

    options = {"device": device}
    model.set_options(options)
    assert options == {"device": device}
    assert "cpu" in model.capabilities().supported_devices
    assert module.scale.device.type == device

    energies, positions_gradient, strain_gradient = reference(system)

    # Keep the system on CPU; LegacyModel moves it to `device` and returns outputs
    # back on CPU with autograd intact.
    system.arrays_backend = "torch"
    cpu_system = system.to(device="cpu", dtype=torch.float32)

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    (energy,) = execute_model(model, [cpu_system], [request], check_consistency=True)
    assert module.seen_device == device

    block = energy.block()
    assert block.values.device.type == "cpu"
    np.testing.assert_allclose(block.values[0, 0].item(), energies.sum(), rtol=1e-5)

    gradient = block.gradient("positions")
    assert gradient.values.device.type == "cpu"
    np.testing.assert_allclose(
        gradient.values[:, :, 0], positions_gradient, rtol=1e-5, atol=1e-5
    )

    gradient = block.gradient("strain")
    assert gradient.values.device.type == "cpu"
    np.testing.assert_allclose(
        gradient.values[0, :, :, 0], strain_gradient, rtol=1e-5, atol=1e-4
    )


def test_set_options_errors():
    capabilities = LegacyModelCapabilities(
        outputs={"energy": ModelOutput(unit="eV", sample_kind="atom")},
        atomic_types=[1],
        interaction_range=CUTOFF,
        length_unit="angstrom",
        supported_devices=["cpu"],
        dtype="float64",
    )
    model = LegacyModel(
        AtomisticModel(HarmonicPairs(K, CUTOFF).eval(), ModelMetadata(), capabilities)
    )
    model.set_options({})

    message = "unknown options for LegacyModel: dtype"
    with pytest.raises(ValueError, match=message):
        model.set_options({"dtype": "float32"})

    message = "unknown options for LegacyModel: foo"
    with pytest.raises(ValueError, match=message):
        model.set_options({"device": "cpu", "foo": "1"})
    assert model._requested_device is None

    message = "invalid device string: not-a-device"
    with pytest.raises(RuntimeError, match=message):
        model.set_options({"device": "not-a-device"})

    message = "failed to find requested device \\(cuda\\)"
    with pytest.raises(RuntimeError, match=message):
        model.set_options({"device": "cuda"})


def test_errors():
    message = "`module` should be a torch.nn.Module"
    with pytest.raises(TypeError, match=message):
        LegacyModel(42)
    message = "`model` must be an AtomisticModel, got <class 'torch.nn.modules.*"
    with pytest.raises(TypeError, match=message):
        LegacyModel(torch.nn.Linear(2, 2))

    atomistic, _ = harmonic_model()
    atomistic._capabilities.length_unit = ""
    message = "this model does not declare a length unit"
    with pytest.raises(ValueError, match=message):
        LegacyModel(atomistic)


def test_plugin(tmp_path, system):
    metatomic.load_plugin(legacy_plugin_path)

    # the plugin recognizes the files exported by AtomisticModel
    path = str(tmp_path / "harmonic-pairs.pt")
    harmonic_pairs_model().save(path)
    model = metatomic.load_model(path)
    assert model.metadata().name == "harmonic pairs"
    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    (options,) = model.requested_pair_lists([request])
    assert options.requested_by == ["HarmonicPairs", "LegacyModel"]

    # the gradients go through the pairs the plugin gives to the model
    (energy,) = execute_model(model, [system], [request], check_consistency=True)
    energies, positions_gradient, strain_gradient = reference(system)
    block = energy.block()
    np.testing.assert_allclose(block.values[0, 0], energies.sum())
    np.testing.assert_allclose(
        np.asarray(block.gradient("positions").values)[:, :, 0], positions_gradient
    )
    np.testing.assert_allclose(
        np.asarray(block.gradient("strain").values)[0, :, :, 0], strain_gradient
    )

    model = metatomic.load_model(path, {"device": "cpu"})
    assert model.metadata().name == "harmonic pairs"

    # the model supports "cpu" and "mps"
    message = "failed to find requested device \\(cuda\\)"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(path, {"device": "cuda"}, plugin_name="metatomic-torch")

    message = "unknown option for metatomic-torch models: 'dtype'"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(path, {"dtype": "float32"}, plugin_name="metatomic-torch")

    message = "plugin 'metatomic-torch' could not load the model"
    not_a_model = tmp_path / "not-a-model.pt"
    not_a_model.write_text("this is not a TorchScript archive")
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(str(not_a_model), plugin_name="metatomic-torch")

    # files exported by another version of metatomic-torch are left to other
    # plugins. `AtomisticModel.save()` always writes a 0.1 version, so this stamps
    # a plain TorchScript module as 0.2.0
    newer = str(tmp_path / "newer.pt")
    torch.jit.save(
        torch.jit.script(torch.nn.Linear(1, 1)),
        newer,
        _extra_files={"metatomic-version": "0.2.0"},
    )
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(newer, plugin_name="metatomic-torch")

    atomistic = harmonic_pairs_model()
    atomistic._capabilities.length_unit = ""
    message = "No length unit was provided"
    with pytest.warns(UserWarning, match=message):
        atomistic.save(path)
    message = "this model does not declare a length unit"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(path, plugin_name="metatomic-torch")


class Harmonic(torch.nn.Module):
    """E = sum_i m_i |r_i|^2, with explicit positions gradients"""

    def __init__(self, input_name: str, gradient_offset: float):
        super().__init__()
        self.input_name = input_name
        # offset added to the explicit gradients, to check they are used as-is
        self.gradient_offset = gradient_offset
        self.requests: List[List[str]] = []

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        return {self.input_name: ModelOutput(unit="u", sample_kind="atom")}

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        gradients = outputs["energy"].explicit_gradients
        self.requests.append(gradients)

        masses = [s.custom_data(self.input_name).block().values for s in systems]
        energies = [
            (m * s.positions**2).sum() for m, s in zip(masses, systems, strict=True)
        ]
        block = TensorBlock(
            values=torch.stack(energies).reshape(-1, 1),
            samples=Labels("system", torch.arange(len(systems)).reshape(-1, 1)),
            components=[],
            properties=Labels("energy", torch.tensor([[0]])),
        )

        if "positions" in gradients:
            samples = []
            values = []
            for i, (m, s) in enumerate(zip(masses, systems, strict=True)):
                atoms = torch.arange(len(s))
                samples.append(
                    torch.stack([torch.full_like(atoms, i)] * 2 + [atoms], 1)
                )
                values.append(2 * m * s.positions.detach() + self.gradient_offset)

            block.add_gradient(
                "positions",
                TensorBlock(
                    values=torch.cat(values).reshape(-1, 3, 1),
                    samples=Labels(["sample", "system", "atom"], torch.cat(samples)),
                    components=[Labels("xyz", torch.tensor([[0], [1], [2]]))],
                    properties=block.properties,
                ),
            )

        return {"energy": TensorMap(Labels("_", torch.tensor([[0]])), [block])}


def harmonic_model(input_name="mass", gradient_offset=0.0):
    capabilities = LegacyModelCapabilities(
        outputs={
            "energy": ModelOutput(
                unit="eV", sample_kind="system", explicit_gradients=["positions"]
            )
        },
        atomic_types=[1, 8],
        interaction_range=0.0,
        length_unit="Angstrom",
        supported_devices=["cpu"],
        dtype="float64",
    )
    module = Harmonic(input_name, gradient_offset).eval()
    return AtomisticModel(module, ModelMetadata(), capabilities), module


def harmonic_system(positions, masses):
    system = system_with_pairs(
        [8] + [1] * (len(positions) - 1), positions, np.zeros((3, 3)), [False] * 3, []
    )
    block = mts.TensorBlock(
        values=np.array(masses, dtype=np.float64).reshape(-1, 1),
        samples=mts.Labels(
            ["system", "atom"],
            np.array([[0, i] for i in range(len(positions))]),
        ),
        components=[],
        properties=mts.Labels.range("mass", 1),
    )
    system.add_custom_data("mass", mts.TensorMap(mts.Labels.range("_", 1), [block]))
    return system


def test_explicit_gradients_and_inputs():
    atomistic, module = harmonic_model(gradient_offset=1.0)
    model = LegacyModel(atomistic)

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    assert model.requested_inputs([request]) == [
        Quantity(name="mass", unit="u", sample_kind="atom")
    ]
    (declared,) = model.capabilities().outputs
    assert declared.gradients == ["positions", "strain"]
    assert model._raw_capabilities().outputs[0].gradients == ["positions"]

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.2, 1.5, 0.3]])
    masses = np.array([16.0, 1.0, 1.0])
    system = harmonic_system(positions, masses)
    (energy,) = execute_model(model, [system], [request], check_consistency=True)

    # only the explicit gradient is requested from the legacy model, the strain
    # gradient comes from autograd
    assert module.requests == [["positions"]]

    block = energy.block()
    np.testing.assert_allclose(
        block.values[0, 0], (masses[:, None] * positions**2).sum()
    )
    np.testing.assert_allclose(
        np.asarray(block.gradient("positions").values).reshape(-1, 3),
        2 * masses[:, None] * positions + 1.0,
    )
    np.testing.assert_allclose(
        np.asarray(block.gradient("strain").values).reshape(3, 3),
        2 * np.einsum("i,ia,ib->ab", masses, positions, positions),
        atol=1e-12,
    )


class ModelOutputWrap:
    def __init__(self):
        self._c = ModelOutput()

    def get_unit(self) -> str:
        return self._c.unit

    def set_unit(self, unit: str):
        self._c.unit = unit

    def get_quantity(self) -> str:
        return self._c.quantity

    def set_quantity(self, quantity: str):
        self._c.quantity = quantity

    def get_per_atom(self) -> bool:
        return self._c.per_atom

    def set_per_atom(self, per_atom: bool):
        self._c.per_atom = per_atom

    def get_sample_kind(self) -> str:
        return self._c.sample_kind

    def set_sample_kind(self, sample_kind: str):
        self._c.sample_kind = sample_kind

    def get_explicit_gradients(self) -> List[str]:
        return self._c.explicit_gradients

    def set_explicit_gradients(self, explicit_gradients: List[str]):
        self._c.explicit_gradients = explicit_gradients


def test_output():
    class TestModule(torch.nn.Module):
        def forward(self, x: ModelOutputWrap) -> ModelOutputWrap:
            return x

    module = TestModule()
    module = torch.jit.script(module)


class LegacyModelCapabilitiesWrap:
    def __init__(self):
        self._c = LegacyModelCapabilities()

    def get_outputs(self) -> Dict[str, ModelOutput]:
        return self._c.outputs

    def get_output(self, name: str) -> ModelOutput:
        return self._c.outputs[name]

    def set_output(self, name: str, output: ModelOutput):
        self._c.outputs[name] = output

    def get_atomic_types(self) -> List[int]:
        return self._c.atomic_types

    def set_atomic_types(self, atomic_types: List[int]):
        self._c.atomic_types = atomic_types

    def get_interaction_range(self) -> float:
        return self._c.interaction_range

    def set_interaction_range(self, interaction_range: float):
        self._c.interaction_range = interaction_range

    def get_length_unit(self) -> str:
        return self._c.length_unit

    def set_length_unit(self, unit: str):
        self._c.length_unit = unit

    def get_supported_devices(self) -> List[str]:
        return self._c.supported_devices

    def set_supported_devices(self, devices: List[str]):
        self._c.supported_devices = devices

    def get_dtype(self) -> str:
        return self._c.dtype

    def set_dtype(self, dtype: str):
        self._c.dtype = dtype


def test_legacy_capabilities():
    class TestModule(torch.nn.Module):
        def forward(
            self, x: LegacyModelCapabilitiesWrap
        ) -> LegacyModelCapabilitiesWrap:
            return x

    module = TestModule()
    module = torch.jit.script(module)


class ModelEvaluationOptionsWrap:
    def __init__(self):
        self._c = ModelEvaluationOptions()

    def get_length_unit(self) -> str:
        return self._c.length_unit

    def set_length_unit(self, unit: str):
        self._c.length_unit = unit

    def get_selected_atoms(self) -> Optional[Labels]:
        return self._c.selected_atoms

    def set_selected_atoms(self, selected_atoms: Optional[Labels]):
        self._c.selected_atoms = selected_atoms

    def get_outputs(self) -> Dict[str, ModelOutput]:
        return self._c.outputs

    def get_output(self, name: str) -> ModelOutput:
        return self._c.outputs[name]

    def set_output(self, name: str, output: ModelOutput):
        self._c.outputs[name] = output


def test_run_options():
    class TestModule(torch.nn.Module):
        def forward(self, x: ModelEvaluationOptionsWrap) -> ModelEvaluationOptionsWrap:
            return x

    module = TestModule()
    module = torch.jit.script(module)
