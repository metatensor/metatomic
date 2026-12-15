import os
import subprocess
import sys
from typing import Dict, List, Optional

import ase.build
import ase.calculators.lj
import ase.md
import ase.units
import metatensor
import numpy as np
import pytest
import torch
from ase.calculators.calculator import PropertyNotImplementedError
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from metatensor_torch import Labels, TensorBlock, TensorMap

import metatomic_lj_test
from metatomic import MetatomicError, Quantity
from metatomic_ase import MetatomicCalculator
from metatomic_ase._calculator import (
    PER_ATOM_QUANTITIES,
    _full_3x3_to_voigt_6_stress,
)
from metatomic_torch import (
    AtomisticModel,
    LegacyModelCapabilities,
    ModelMetadata,
    ModelOutput,
    System,
)
from metatomic_torch.o3 import SymmetrizedModel

from ._tests_utils import ALL_DEVICE_DTYPE, STR_TO_DTYPE


def request(name, sample_kind="system", unit=""):
    return Quantity(name=name, unit=unit, sample_kind=sample_kind)


def device_dtype_params(mps_reason):
    """``ALL_DEVICE_DTYPE``, with MPS marked as a known failure."""
    mark = pytest.mark.xfail(reason=mps_reason, strict=True)
    return [
        pytest.param(d, t, marks=mark) if d == "mps" else (d, t)
        for d, t in ALL_DEVICE_DTYPE
    ]


# models with a length unit other than angstrom give wrong energies on MPS
MPS_UNITS = device_dtype_params("execute_model converts length units wrongly on MPS")
# exported models return Metal values with CPU labels through the legacy plugin
MPS_PLUGIN = device_dtype_params("legacy plugin returns CPU labels for MPS values")


CUTOFF = 5.0
SIGMA = 1.5808
EPSILON = 0.1729


@pytest.fixture
def model():
    model = metatomic_lj_test.lennard_jones_model(
        atomic_type=28,
        cutoff=CUTOFF,
        sigma=SIGMA,
        epsilon=EPSILON,
        length_unit="Angstrom",
        energy_unit="eV",
        with_extension=False,
    )
    # lj-test declares this variant per-atom, but the stress is always per-system
    model._capabilities.outputs[
        "non_conservative_stress/doubled"
    ].sample_kind = "system"
    return model


@pytest.fixture
def model_different_units():
    return metatomic_lj_test.lennard_jones_model(
        atomic_type=28,
        cutoff=CUTOFF / ase.units.Bohr,
        sigma=SIGMA / ase.units.Bohr,
        epsilon=EPSILON / ase.units.kJ * ase.units.mol,
        length_unit="Bohr",
        energy_unit="kJ/mol",
        with_extension=False,
    )


@pytest.fixture
def atoms():
    np.random.seed(0xDEADBEEF)

    atoms = ase.build.make_supercell(
        ase.build.bulk("Ni", "fcc", a=3.6, cubic=True), 2 * np.eye(3)
    )
    atoms.positions += 0.2 * np.random.rand(*atoms.positions.shape)

    return atoms


def check_against_ase_lj(atoms, calculator, dtype):
    ref = atoms.copy()
    ref.calc = ase.calculators.lj.LennardJones(
        sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
    )

    atoms.calc = calculator

    if dtype == "float32":
        rtol = 1e-5
        atol = 1e-5
    elif dtype == "float64":
        rtol = 1e-5
        atol = 1e-8
    else:
        raise ValueError(f"unsupported dtype: {dtype}")

    assert np.allclose(
        ref.get_potential_energy(), atoms.get_potential_energy(), atol=atol, rtol=rtol
    )
    assert np.allclose(
        ref.get_potential_energies(),
        atoms.get_potential_energies(),
        atol=atol,
        rtol=rtol,
    )
    assert np.allclose(ref.get_forces(), atoms.get_forces(), atol=atol, rtol=rtol)
    assert np.allclose(ref.get_stress(), atoms.get_stress(), atol=atol, rtol=rtol)


def _set_model_dtype(model, dtype):
    model._capabilities.dtype = dtype
    model._model_dtype = STR_TO_DTYPE[dtype]
    return model


@pytest.mark.parametrize("device,dtype", MPS_UNITS)
def test_python_model(model, model_different_units, atoms, device, dtype):
    model = _set_model_dtype(model, dtype)
    model_different_units = _set_model_dtype(model_different_units, dtype)

    check_against_ase_lj(
        atoms,
        MetatomicCalculator(
            model,
            check_consistency=True,
            uncertainty_threshold=None,
            device=device,
        ),
        dtype=dtype,
    )
    check_against_ase_lj(
        atoms,
        MetatomicCalculator(
            model_different_units,
            check_consistency=True,
            uncertainty_threshold=None,
            device=device,
        ),
        dtype=dtype,
    )


@pytest.mark.parametrize("device,dtype", MPS_UNITS)
def test_torch_script_model(model, model_different_units, atoms, device, dtype):
    model = _set_model_dtype(model, dtype)
    model_different_units = _set_model_dtype(model_different_units, dtype)

    model = torch.jit.script(model)
    check_against_ase_lj(
        atoms,
        MetatomicCalculator(
            model,
            check_consistency=True,
            uncertainty_threshold=None,
            device=device,
        ),
        dtype=dtype,
    )

    model_different_units = torch.jit.script(model_different_units)
    check_against_ase_lj(
        atoms,
        MetatomicCalculator(
            model_different_units,
            check_consistency=True,
            uncertainty_threshold=None,
            device=device,
        ),
        dtype=dtype,
    )


@pytest.mark.parametrize("device,dtype", MPS_PLUGIN)
def test_exported_model(tmpdir, model, model_different_units, atoms, device, dtype):
    model = _set_model_dtype(model, dtype)
    model_different_units = _set_model_dtype(model_different_units, dtype)

    path = os.path.join(tmpdir, "exported-model.pt")
    model.save(path)
    check_against_ase_lj(
        atoms,
        MetatomicCalculator(
            path,
            check_consistency=True,
            uncertainty_threshold=None,
            device=device,
        ),
        dtype=dtype,
    )

    model_different_units.save(path)
    check_against_ase_lj(
        atoms,
        MetatomicCalculator(
            path,
            check_consistency=True,
            uncertainty_threshold=None,
            device=device,
        ),
        dtype=dtype,
    )


@pytest.mark.parametrize("non_conservative", [True, False])
def test_get_properties(model, atoms, non_conservative):
    atoms.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        non_conservative=non_conservative,
        uncertainty_threshold=None,
    )

    properties = atoms.get_properties(["energy", "energies", "forces", "stress"])

    assert np.all(properties["energies"] == atoms.get_potential_energies())
    assert np.all(properties["energy"] == atoms.get_potential_energy())
    assert np.all(properties["forces"] == atoms.get_forces())
    assert np.all(properties["stress"] == atoms.get_stress())

    # check that we can use all of the `.get_xxx` functions independantly
    atoms.calc = MetatomicCalculator(
        model, non_conservative=non_conservative, uncertainty_threshold=None
    )
    atoms.get_potential_energy()

    atoms.calc = MetatomicCalculator(
        model, non_conservative=non_conservative, uncertainty_threshold=None
    )
    atoms.get_potential_energies()

    atoms.calc = MetatomicCalculator(
        model, non_conservative=non_conservative, uncertainty_threshold=None
    )
    atoms.get_forces()

    atoms.calc = MetatomicCalculator(
        model, non_conservative=non_conservative, uncertainty_threshold=None
    )
    atoms.get_stress()


@pytest.mark.xfail(
    reason="SymmetrizedModel declares 'energy/doubled/unsymmetrized', which "
    "metatomic.execute_model rejects as a variant name",
    strict=True,
)
@pytest.mark.parametrize("scripted", [False, True])
def test_explicit_gradients(model, atoms, scripted):
    # forces and stress come from the explicit gradients of a SymmetrizedModel, in
    # both calculate() and the batched compute_energy()
    wrapped = SymmetrizedModel.wrap(model, max_angular_momentum_grid=1, batch_size=2)
    if scripted:
        wrapped = torch.jit.script(wrapped)
    calculator = MetatomicCalculator(
        wrapped, check_consistency=True, uncertainty_threshold=None
    )

    structures = [atoms, atoms.repeat((1, 1, 2))]
    references = []
    for structure in structures:
        reference = structure.copy()
        reference.calc = ase.calculators.lj.LennardJones(
            sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
        )
        references.append(reference)

    atoms.calc = calculator
    assert np.allclose(references[0].get_forces(), atoms.get_forces())
    assert np.allclose(references[0].get_stress(), atoms.get_stress())
    assert np.allclose(
        references[0].get_potential_energy(), atoms.get_potential_energy()
    )

    results = calculator.compute_energy(structures, compute_forces_and_stresses=True)
    for index, reference in enumerate(references):
        assert np.allclose(results["energy"][index], reference.get_potential_energy())
        assert np.allclose(results["forces"][index], reference.get_forces())
        assert np.allclose(results["stress"][index], reference.get_stress(voigt=False))


def test_accuracy_warning(model, atoms):
    # our dummy model artificially gives a high uncertainty for large structures
    big_atoms = atoms * (2, 2, 2)
    big_atoms.calc = MetatomicCalculator(model, check_consistency=True)

    message = "Some of the atomic energy uncertainties are larger than the threshold"
    with pytest.warns(UserWarning, match=message):
        big_atoms.get_forces()


def accuracy_is_zero_error(atoms):
    match = "`uncertainty_threshold` is 0.0 but must be positive"
    with pytest.raises(ValueError, match=match):
        atoms.calc = MetatomicCalculator(model, uncertainty_threshold=0.0)


def test_run_model(tmpdir, model, atoms):
    ref = atoms.copy()
    ref.calc = ase.calculators.lj.LennardJones(
        sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
    )

    path = os.path.join(tmpdir, "exported-model.pt")
    model.save(path)
    calculator = MetatomicCalculator(
        path, check_consistency=True, uncertainty_threshold=None
    )

    first_mask = [a % 2 == 0 for a in range(len(atoms))]
    first_half = metatensor.Labels(
        ["system", "atom"],
        np.array([[0, a] for a in range(len(atoms)) if a % 2 == 0], dtype=np.int32),
    )

    second_mask = [a % 2 == 1 for a in range(len(atoms))]
    second_half = metatensor.Labels(
        ["system", "atom"],
        np.array([[0, a] for a in range(len(atoms)) if a % 2 == 1], dtype=np.int32),
    )

    # check overall prediction
    requested = {"energy": request("energy", unit="eV")}
    outputs = calculator.run_model(atoms, outputs=requested)
    assert np.allclose(
        ref.get_potential_energy(), outputs["energy"].block().values.item()
    )

    # check per atom energy
    requested = {"energy": request("energy", "atom", unit="eV")}
    outputs = calculator.run_model(atoms, outputs=requested, selected_atoms=first_half)
    first_energies = np.asarray(outputs["energy"].block().values).reshape(-1)

    outputs = calculator.run_model(atoms, outputs=requested, selected_atoms=second_half)
    second_energies = np.asarray(outputs["energy"].block().values).reshape(-1)

    expected = ref.get_potential_energies()
    assert np.allclose(expected[first_mask], first_energies)
    assert np.allclose(expected[second_mask], second_energies)

    # check total energy
    requested = {"energy": request("energy", unit="eV")}
    outputs = calculator.run_model(atoms, outputs=requested, selected_atoms=first_half)
    first_energies = np.asarray(outputs["energy"].block().values).reshape(-1)

    outputs = calculator.run_model(atoms, outputs=requested, selected_atoms=second_half)
    second_energies = np.asarray(outputs["energy"].block().values).reshape(-1)

    expected = ref.get_potential_energy()
    assert np.allclose(expected, first_energies + second_energies)

    # check batched prediction
    requested = {"energy": request("energy", unit="eV")}
    outputs = calculator.run_model([atoms, atoms], outputs=requested)
    assert np.allclose(
        ref.get_potential_energy(), outputs["energy"].block().values[[0]]
    )

    # check non-conservative forces and stresses
    requested = {
        "energy": request("energy", unit="eV"),
        "non_conservative_force": request(
            "non_conservative_force", "atom", unit="eV/A"
        ),
        "non_conservative_stress": request("non_conservative_stress", unit="eV/A^3"),
    }
    outputs = calculator.run_model([atoms, atoms], outputs=requested)
    assert np.allclose(
        ref.get_potential_energy(), outputs["energy"].block().values[[0]]
    )
    assert np.allclose(
        ref.get_potential_energy(), outputs["energy"].block().values[[1]]
    )
    assert "non_conservative_force" in outputs

    shape = (2 * len(atoms), 3, 1)
    assert outputs["non_conservative_force"].block().values.shape == shape
    assert "non_conservative_stress" in outputs
    assert outputs["non_conservative_stress"].block().values.shape == (2, 3, 3, 1)


@pytest.mark.parametrize("non_conservative", [True, False])
@pytest.mark.parametrize("per_atom", [True, False])
def test_compute_energy(tmpdir, model, atoms, non_conservative, per_atom):
    ref = atoms.copy()
    ref.calc = ase.calculators.lj.LennardJones(
        sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
    )

    path = os.path.join(tmpdir, "exported-model.pt")
    model.save(path)
    calculator = MetatomicCalculator(
        path,
        check_consistency=True,
        non_conservative=non_conservative,
    )

    results = calculator.compute_energy(atoms, per_atom=per_atom)
    if per_atom:
        energies = results["energies"]
        assert np.allclose(ref.get_potential_energies(), energies)
    assert np.allclose(ref.get_potential_energy(), results["energy"])

    results = calculator.compute_energy(
        atoms, compute_forces_and_stresses=True, per_atom=per_atom
    )
    assert np.allclose(ref.get_potential_energy(), results["energy"])
    if not non_conservative:
        assert np.allclose(ref.get_forces(), results["forces"])
        assert np.allclose(
            ref.get_stress(), _full_3x3_to_voigt_6_stress(results["stress"])
        )
    if per_atom:
        assert np.allclose(ref.get_potential_energies(), results["energies"])

    results = calculator.compute_energy([atoms, atoms], per_atom=per_atom)
    assert np.allclose(ref.get_potential_energy(), results["energy"][0])
    assert np.allclose(ref.get_potential_energy(), results["energy"][1])
    if per_atom:
        assert np.allclose(ref.get_potential_energies(), results["energies"][0])
        assert np.allclose(ref.get_potential_energies(), results["energies"][1])

    results = calculator.compute_energy(
        [atoms, atoms],
        compute_forces_and_stresses=True,
        per_atom=per_atom,
    )
    assert np.allclose(ref.get_potential_energy(), results["energy"][0])
    assert np.allclose(ref.get_potential_energy(), results["energy"][1])
    if not non_conservative:
        assert np.allclose(ref.get_forces(), results["forces"][0])
        assert np.allclose(ref.get_forces(), results["forces"][1])
        assert np.allclose(
            ref.get_stress(), _full_3x3_to_voigt_6_stress(results["stress"][0])
        )
        assert np.allclose(
            ref.get_stress(), _full_3x3_to_voigt_6_stress(results["stress"][1])
        )
    if per_atom:
        assert np.allclose(ref.get_potential_energies(), results["energies"][0])
        assert np.allclose(ref.get_potential_energies(), results["energies"][1])

    atoms_no_pbc = atoms.copy()
    atoms_no_pbc.pbc = [False, False, False]
    assert "stress" not in calculator.compute_energy(atoms_no_pbc)


def test_serialize_ase(tmpdir, model, atoms):
    calculator = MetatomicCalculator(model, uncertainty_threshold=None)

    message = (
        "can not save metatensor model in ASE `todict`, please initialize "
        "`MetatomicCalculator` with a path to a saved model file"
    )
    with pytest.raises(RuntimeError, match=message):
        calculator.todict()

    # save with exported model
    path = os.path.join(tmpdir, "exported-model.pt")
    model.save(path)

    calculator = MetatomicCalculator(path, uncertainty_threshold=None)
    data = calculator.todict()
    _ = MetatomicCalculator.fromdict(data)

    # check the standard trajectory format of ASE, which uses `todict`/`fromdict`
    atoms.calc = MetatomicCalculator(path, uncertainty_threshold=None)
    with tmpdir.as_cwd():
        dyn = ase.md.VelocityVerlet(
            atoms,
            timestep=2 * ase.units.fs,
            trajectory="file.traj",
        )
        dyn.run(10)
        dyn.close()

        atoms = ase.io.read("file.traj", "-1")
        assert atoms.calc is not None


@pytest.mark.parametrize("device,dtype", MPS_PLUGIN)
def test_dtype_device(tmpdir, model, atoms, device, dtype):
    ref = atoms.copy()
    ref.calc = ase.calculators.lj.LennardJones(
        sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
    )
    expected = ref.get_potential_energy()
    path = os.path.join(tmpdir, "exported-model.pt")

    capabilities = model.capabilities()
    capabilities.dtype = dtype
    # only keep the intial outputs, this is a workaround for the compatibility code in
    # AtomisticModel which adds deprecated duplicate outputs to the capabilities
    capabilities.outputs = {
        name: capabilities.outputs[name]
        for name in model._model_capabilities_outputs_names
    }

    # re-create the model with a different dtype
    dtype_model = AtomisticModel(
        model.module.to(STR_TO_DTYPE[dtype]),
        model.metadata(),
        capabilities,
    )

    dtype_model.save(path)
    atoms.calc = MetatomicCalculator(
        path, check_consistency=True, device=device, uncertainty_threshold=None
    )
    assert np.allclose(atoms.get_potential_energy(), expected)


def test_model_with_extensions(tmpdir, atoms, capfd):
    ref = atoms.copy()
    ref.calc = ase.calculators.lj.LennardJones(
        sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
    )

    model_path = os.path.join(tmpdir, "model.pt")
    extensions_directory = os.path.join(tmpdir, "extensions")

    # use forward slash as path separator even on windows. This removes the need to
    # escape the path below
    model_path = model_path.replace("\\", "/")
    extensions_directory = extensions_directory.replace("\\", "/")

    # export the model in a sub-process, to prevent loading of the extension in the
    # current interpreter (until we try to execute the code)
    script = f"""
import metatomic_lj_test

model = metatomic_lj_test.lennard_jones_model(
    atomic_type=28,
    cutoff={CUTOFF},
    sigma={SIGMA},
    epsilon={EPSILON},
    length_unit="Angstrom",
    energy_unit="eV",
    with_extension=True,
)

model.save("{model_path}", collect_extensions="{extensions_directory}")
    """

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        cwd=tmpdir,
        capture_output=True,
    )

    message = (
        "This is likely due to missing TorchScript extensions.\n"
        "Make sure to provide the path to the extensions directory if "
        "your extensions are not installed system-wide."
    )
    with pytest.raises(MetatomicError, match=message):
        MetatomicCalculator(model_path, check_consistency=True)

    # the legacy plugin prints warnings about the missing extension to stderr
    assert "failed to load TorchScript extension" in capfd.readouterr().err

    # Now actually loading the extensions
    atoms.calc = MetatomicCalculator(
        model_path,
        extensions_directory=extensions_directory,
        check_consistency=True,
        uncertainty_threshold=None,
    )

    assert np.allclose(ref.get_potential_energy(), atoms.get_potential_energy())


class MultipleOutputModel(torch.nn.Module):
    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        results = {}
        device = systems[0].positions.device
        for name, requested in outputs.items():
            assert requested.sample_kind == "system"

            block = TensorBlock(
                values=torch.tensor([[0.0]], dtype=torch.float64, device=device),
                samples=Labels("system", torch.tensor([[0]], device=device)),
                components=torch.jit.annotate(List[Labels], []),
                properties=Labels(
                    name.split(":")[0], torch.tensor([[0]], device=device)
                ),
            )
            tensor = TensorMap(Labels("_", torch.tensor([[0]], device=device)), [block])
            results[name] = tensor

        return results


def test_additional_outputs(atoms):
    capabilities = LegacyModelCapabilities(
        outputs={
            "energy": ModelOutput(sample_kind="system", unit="eV"),
            "test::test": ModelOutput(sample_kind="system"),
            "another::one": ModelOutput(sample_kind="system"),
        },
        atomic_types=[28],
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
        length_unit="Angstrom",
    )
    model = AtomisticModel(MultipleOutputModel().eval(), ModelMetadata(), capabilities)

    atoms.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        uncertainty_threshold=None,
    )

    assert atoms.get_potential_energy() == 0.0
    assert atoms.calc.additional_outputs == {}

    atoms.calc = MetatomicCalculator(
        model,
        additional_outputs={
            "test::test": request("test::test"),
            "another::one": request("another::one"),
        },
        check_consistency=True,
        uncertainty_threshold=None,
    )
    assert atoms.get_potential_energy() == 0.0

    test = atoms.calc.additional_outputs["test::test"]
    assert test.block().properties.names == ["test"]

    another = atoms.calc.additional_outputs["another::one"]
    assert another.block().properties.names == ["another"]


@pytest.mark.parametrize("non_conservative", [True, False])
def test_variants(atoms, model, non_conservative):
    atoms.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        non_conservative=non_conservative,
        uncertainty_threshold=None,
    )

    atoms_variant = atoms.copy()
    atoms_variant.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        non_conservative=non_conservative,
        variants={"energy": "doubled"},
        uncertainty_threshold=None,
    )

    np.allclose(
        2.0 * atoms.get_potential_energy(), atoms_variant.get_potential_energy()
    )
    np.allclose(2.0 * atoms.get_forces(), atoms_variant.get_forces())
    np.allclose(2.0 * atoms.get_stress(), atoms_variant.get_stress())


@pytest.mark.parametrize(
    "default_output",
    [
        "energy",
        "energy_uncertainty",
        "non_conservative_force",
        "non_conservative_stress",
    ],
)
def test_variant_default(atoms, model, default_output):
    """Allow setting a variant explicitly to None to use the default output."""

    atoms.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        non_conservative=True,
        uncertainty_threshold=None,
    )

    variants = {
        v: "doubled"
        for v in [
            "energy",
            "energy_uncertainty",
            "non_conservative_force",
            "non_conservative_stress",
        ]
    }
    variants[default_output] = None
    if default_output == "non_conservative_force":
        # non_conservative_force/stress must be overridden together (or not at all);
        # dropping the other one lets it fall back to the "energy" variant instead of
        # conflicting with the explicit `None` above.
        del variants["non_conservative_stress"]
    elif default_output == "non_conservative_stress":
        del variants["non_conservative_force"]

    atoms_variant = atoms.copy()
    atoms_variant.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        non_conservative=True,
        variants=variants,
        uncertainty_threshold=None,
    )

    # the reference LJ model draws fresh random noise for its non-conservative
    # outputs (see metatomic_lj_test.pure.LennardJonesPurePyTorch.forward) on every
    # forward pass; without resetting the RNG to the same state before each
    # calculator's forces/stress computation, "doubled" (an exact 2x of whatever was
    # drawn) would be compared against an unrelated, independently-drawn value
    torch.manual_seed(0)
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()

    torch.manual_seed(0)
    energy_variant = atoms_variant.get_potential_energy()
    forces_variant = atoms_variant.get_forces()
    stress_variant = atoms_variant.get_stress()

    if default_output == "energy":
        assert np.allclose(energy, energy_variant)
        assert np.allclose(2.0 * forces, forces_variant)
        assert np.allclose(2.0 * stress, stress_variant)
    elif default_output == "non_conservative_force":
        assert np.allclose(2.0 * energy, energy_variant)
        assert np.allclose(forces, forces_variant)
        assert np.allclose(2.0 * stress, stress_variant)
    elif default_output == "non_conservative_stress":
        assert np.allclose(2.0 * energy, energy_variant)
        assert np.allclose(2.0 * forces, forces_variant)
        assert np.allclose(stress, stress_variant)


@pytest.mark.parametrize("force_is_None", [True, False])
def test_variant_non_conservative_error(atoms, model, force_is_None):
    variants = {
        "energy": "doubled",
        "non_conservative_force": "doubled",
        "non_conservative_stress": "doubled",
    }

    if force_is_None:
        variants["non_conservative_force"] = None
    else:
        variants["non_conservative_stress"] = None

    match = "must either be both `None` or both not `None`."
    with pytest.raises(ValueError, match=match):
        MetatomicCalculator(
            model,
            check_consistency=True,
            non_conservative=True,
            variants=variants,
            uncertainty_threshold=None,
        )


@pytest.mark.parametrize("non_conservative", ["on", "off", "invalid"])
def test_non_conservative_invalid_raises(model, non_conservative):
    """Passing an invalid non_conservative value raises ValueError."""
    message = (
        "non_conservative must be one of \\[True, False, 'forces', 'stress'\\], "
        f"got '{non_conservative}'"
    )
    with pytest.raises(ValueError, match=message):
        MetatomicCalculator(model, non_conservative=non_conservative)


@pytest.mark.parametrize("non_conservative", ["forces", "stress"])
def test_non_conservative_mixed_modes(tmpdir, model, atoms, non_conservative):
    """'forces' mode uses NC forces + autograd stress; 'stress' mode is the reverse"""
    ref = atoms.copy()
    ref.calc = ase.calculators.lj.LennardJones(
        sigma=SIGMA, epsilon=EPSILON, rc=CUTOFF, ro=CUTOFF, smooth=False
    )

    path = os.path.join(tmpdir, "exported-model.pt")
    model.save(path)

    # Conservative reference via calculate()
    calc_ref = MetatomicCalculator(
        path, check_consistency=True, non_conservative=False, uncertainty_threshold=None
    )
    atoms.calc = calc_ref
    ref_forces = atoms.get_forces()
    ref_stress = atoms.get_stress()

    # Mixed-mode calculator
    calc = MetatomicCalculator(
        path,
        check_consistency=True,
        non_conservative=non_conservative,
        uncertainty_threshold=None,
    )
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()

    np.testing.assert_allclose(ref.get_potential_energy(), energy, rtol=1e-5)
    assert forces.shape == ref_forces.shape
    assert stress.shape == ref_stress.shape

    if non_conservative == "stress":
        # Forces come from autograd — must match conservative reference
        np.testing.assert_allclose(ref_forces, forces, rtol=1e-5, atol=1e-8)
    elif non_conservative == "forces":
        # Stress comes from autograd — must match conservative reference
        np.testing.assert_allclose(ref_stress, stress, rtol=1e-5, atol=1e-8)


def test_model_without_energy(atoms):
    """
    Test that a MetatomicCalculator can be created with a model without energy
    output.
    """

    # Create a model that only outputs a custom property, no energy
    class NoEnergyModel(torch.nn.Module):
        def forward(
            self,
            systems: List[System],
            outputs: Dict[str, ModelOutput],
            selected_atoms: Optional[Labels] = None,
        ) -> Dict[str, TensorMap]:
            results = {}
            for name in outputs:
                # Return dummy data for each requested output
                block = TensorBlock(
                    values=torch.tensor([[1.0]], dtype=torch.float64),
                    samples=Labels("system", torch.tensor([[0]])),
                    components=torch.jit.annotate(List[Labels], []),
                    properties=Labels(name.split(":")[0], torch.tensor([[0]])),
                )
                tensor = TensorMap(Labels("_", torch.tensor([[0]])), [block])
                results[name] = tensor
            return results

    # Create model capabilities without energy output
    capabilities = LegacyModelCapabilities(
        outputs={
            "feature": ModelOutput(sample_kind="system"),
            "custom::output": ModelOutput(sample_kind="system"),
        },
        atomic_types=[28],
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
        length_unit="Angstrom",
    )
    model = AtomisticModel(NoEnergyModel().eval(), ModelMetadata(), capabilities)

    # Should be able to create calculator without error
    calc = MetatomicCalculator(
        model,
        check_consistency=True,
        uncertainty_threshold=None,
    )

    # The calculator should work for additional outputs
    atoms.calc = MetatomicCalculator(
        model,
        additional_outputs={"feature": request("feature")},
        check_consistency=True,
        uncertainty_threshold=None,
    )

    # Should be able to call run_model directly with custom outputs
    outputs = atoms.calc.run_model(
        atoms,
        outputs={"feature": request("feature")},
    )
    assert "feature" in outputs

    # But trying to get energy should fail with a clear error
    match = "does not support energy-related properties"
    with pytest.raises(PropertyNotImplementedError, match=match):
        atoms.get_potential_energy()

    with pytest.raises(PropertyNotImplementedError, match=match):
        atoms.get_forces()

    # compute_energy should also fail
    match = "does not support energy computation"
    with pytest.raises(ValueError, match=match):
        calc.compute_energy(atoms)


class AdditionalInputModel(torch.nn.Module):
    def __init__(self, inputs: Dict[str, ModelOutput]):
        super().__init__()
        self._requested_inputs = inputs

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        return self._requested_inputs

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        return {
            ("extra::" + input): systems[0].get_data(input)
            for input in self._requested_inputs
        }


def test_additional_input(atoms):
    inputs = {
        "mass": ModelOutput(unit="u", sample_kind="atom"),
        "velocity": ModelOutput(unit="A/fs", sample_kind="atom"),
        "charge": ModelOutput(unit="e", sample_kind="atom"),
        "ase::initial_charges": ModelOutput(unit="e", sample_kind="atom"),
    }
    outputs = {("extra::" + n): inputs[n] for n in inputs}
    capabilities = LegacyModelCapabilities(
        outputs=outputs,
        atomic_types=[28],
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
        length_unit="Angstrom",
    )

    model = AtomisticModel(
        AdditionalInputModel(inputs).eval(), ModelMetadata(), capabilities
    )
    MaxwellBoltzmannDistribution(atoms, temperature_K=300.0)
    atoms.set_initial_charges([0.0] * len(atoms))
    calculator = MetatomicCalculator(model, check_consistency=True)
    requests = {
        name: request(name, output.sample_kind, output.unit)
        for name, output in outputs.items()
    }
    results = calculator.run_model(atoms, requests)
    for name, tensor in results.items():
        head, name = name.split("::", maxsplit=1)
        assert head == "extra"
        assert name in inputs

        values = np.asarray(tensor.block(0).values)

        expected = PER_ATOM_QUANTITIES[name]["getter"](atoms).reshape(values.shape)
        if name == "velocity":
            # ase velocity is in (eV/u)^(1/2) and we requested A/fs
            expected /= ase.units.Angstrom / ase.units.fs

        assert np.allclose(values, expected)


class SpinEnergyModel(torch.nn.Module):
    """Model that requests ``spin_multiplicity`` and returns an energy scaled by it."""

    _requested_inputs: Dict[str, ModelOutput]

    def __init__(self):
        super().__init__()
        self._requested_inputs = {
            "spin_multiplicity": ModelOutput(unit="", sample_kind="system"),
        }

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        return self._requested_inputs

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        device = systems[0].positions.device
        values = []
        for system in systems:
            spin = system.get_data("spin_multiplicity").block(0).values[0, 0]
            values.append(10.0 * spin)
        n_systems = len(systems)
        block = TensorBlock(
            values=torch.stack(values).reshape(n_systems, 1).to(torch.float64),
            samples=Labels(
                "system",
                torch.arange(n_systems, device=device).reshape(n_systems, 1),
            ),
            components=torch.jit.annotate(List[Labels], []),
            properties=Labels("energy", torch.tensor([[0]], device=device)),
        )
        return {
            "energy": TensorMap(
                Labels("_", torch.tensor([[0]], device=device)), [block]
            )
        }


def _spin_energy_model():
    capabilities = LegacyModelCapabilities(
        outputs={"energy": ModelOutput(sample_kind="system", unit="eV")},
        atomic_types=[28],
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
        length_unit="Angstrom",
    )
    return AtomisticModel(SpinEnergyModel().eval(), ModelMetadata(), capabilities)


def test_spin_multiplicity_input_value(atoms):
    """The spin set in atoms.info propagates into the model."""
    calculator = MetatomicCalculator(_spin_energy_model(), check_consistency=True)

    for spin in (1, 2, 5):
        atoms.info["spin"] = spin
        energy = calculator.run_model(atoms, {"energy": request("energy", unit="eV")})
        assert float(energy["energy"].block(0).values[0, 0]) == pytest.approx(
            10.0 * spin
        )


def test_spin_multiplicity_input_default(atoms):
    """When atoms.info has no "spin" key, spin_multiplicity defaults to 1."""
    atoms.info.pop("spin", None)
    calculator = MetatomicCalculator(_spin_energy_model(), check_consistency=True)
    energy = calculator.run_model(atoms, {"energy": request("energy", unit="eV")})
    assert float(energy["energy"].block(0).values[0, 0]) == pytest.approx(10.0)


def test_spin_multiplicity_cache_invalidation(atoms):
    """Mutating ``atoms.info["spin"]`` between energy calls forces a recompute."""
    atoms.calc = MetatomicCalculator(
        _spin_energy_model(),
        check_consistency=True,
        uncertainty_threshold=None,
    )

    atoms.info["spin"] = 1
    assert atoms.get_potential_energy() == pytest.approx(10.0)

    atoms.info["spin"] = 3
    # without the check_state override, ASE would return the cached 10.0
    assert atoms.get_potential_energy() == pytest.approx(30.0)

    # check_state should explicitly report the input as changed
    atoms_changed = atoms.copy()
    atoms_changed.info["spin"] = 7
    assert "spin_multiplicity" in atoms.calc.check_state(atoms_changed)


def test_spin_multiplicity_export_roundtrip(atoms, tmp_path):
    """Reloaded models still request ``spin_multiplicity`` as a per-system input."""
    from metatomic_torch import load_atomistic_model

    path = tmp_path / "spin_model.pt"
    _spin_energy_model().save(str(path))
    loaded = load_atomistic_model(str(path))

    requested = loaded.requested_inputs(use_new_names=True)
    assert "spin_multiplicity" in requested
    assert requested["spin_multiplicity"].sample_kind == "system"

    atoms.info["spin"] = 2
    calculator = MetatomicCalculator(loaded, check_consistency=True)
    energy = calculator.run_model(atoms, {"energy": request("energy", unit="eV")})
    assert float(energy["energy"].block(0).values[0, 0]) == pytest.approx(20.0)


class ChargeEnergyModel(torch.nn.Module):
    """Model that requests per-system ``charge`` and returns an energy scaled by it."""

    _requested_inputs: Dict[str, ModelOutput]

    def __init__(self):
        super().__init__()
        self._requested_inputs = {
            "charge": ModelOutput(unit="e", sample_kind="system"),
        }

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        return self._requested_inputs

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        device = systems[0].positions.device
        values = []
        for system in systems:
            charge = system.get_data("charge").block(0).values[0, 0]
            values.append(100.0 * charge)
        n_systems = len(systems)
        block = TensorBlock(
            values=torch.stack(values).reshape(n_systems, 1).to(torch.float64),
            samples=Labels(
                "system",
                torch.arange(n_systems, device=device).reshape(n_systems, 1),
            ),
            components=torch.jit.annotate(List[Labels], []),
            properties=Labels("energy", torch.tensor([[0]], device=device)),
        )
        return {
            "energy": TensorMap(
                Labels("_", torch.tensor([[0]], device=device)), [block]
            )
        }


def _charge_energy_model():
    capabilities = LegacyModelCapabilities(
        outputs={"energy": ModelOutput(sample_kind="system", unit="eV")},
        atomic_types=[28],
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
        length_unit="Angstrom",
    )
    return AtomisticModel(ChargeEnergyModel().eval(), ModelMetadata(), capabilities)


def test_per_system_charge_input_value(atoms):
    """The total charge set in atoms.info propagates into the model."""
    calculator = MetatomicCalculator(_charge_energy_model(), check_consistency=True)

    for charge in (-1.0, 0.0, 0.5, 2.0):
        atoms.info["charge"] = charge
        energy = calculator.run_model(atoms, {"energy": request("energy", unit="eV")})
        assert float(energy["energy"].block(0).values[0, 0]) == pytest.approx(
            100.0 * charge
        )


def test_per_system_charge_input_default(atoms):
    """When atoms.info has no "charge" key, the total charge defaults to 0."""
    atoms.info.pop("charge", None)
    atoms.set_initial_charges([0.25] * len(atoms))
    calculator = MetatomicCalculator(_charge_energy_model(), check_consistency=True)
    energy = calculator.run_model(atoms, {"energy": request("energy", unit="eV")})
    assert float(energy["energy"].block(0).values[0, 0]) == pytest.approx(0.0)


def test_per_system_charge_cache_invalidation(atoms):
    """Mutating ``atoms.info["charge"]`` between energy calls forces a recompute."""
    atoms.calc = MetatomicCalculator(
        _charge_energy_model(),
        check_consistency=True,
        uncertainty_threshold=None,
    )

    atoms.info["charge"] = 1.0
    assert atoms.get_potential_energy() == pytest.approx(100.0)

    atoms.info["charge"] = -2.0
    assert atoms.get_potential_energy() == pytest.approx(-200.0)

    atoms_changed = atoms.copy()
    atoms_changed.info["charge"] = 5.0
    assert "charge" in atoms.calc.check_state(atoms_changed)


def test_compute_energy_uses_requested_inputs(atoms):
    """``compute_energy`` must pass requested inputs like ``calculate`` does."""
    cases = (
        (_spin_energy_model, "spin", (1, 2, 5), 10.0),
        (_charge_energy_model, "charge", (-1.0, 0.0, 0.5, 2.0), 100.0),
    )
    for model_factory, key, values, scale in cases:
        calculator = MetatomicCalculator(
            model_factory(),
            check_consistency=True,
            uncertainty_threshold=None,
        )
        for value in values:
            atoms.info[key] = value
            atoms.calc = MetatomicCalculator(
                model_factory(),
                check_consistency=True,
                uncertainty_threshold=None,
            )
            expected = atoms.get_potential_energy()
            assert calculator.compute_energy(atoms)["energy"] == pytest.approx(expected)
            assert calculator.compute_energy([atoms])["energy"][0] == pytest.approx(
                expected
            )
            assert expected == pytest.approx(scale * value)


def test_compute_energy_requested_inputs_batched(atoms):
    """Each structure in a ``compute_energy`` batch keeps its own charge and spin."""
    charged = []
    for charge in (-1.0, 0.0, 2.0):
        structure = atoms.copy()
        structure.info["charge"] = charge
        charged.append(structure)

    charge_calc = MetatomicCalculator(
        _charge_energy_model(),
        check_consistency=True,
        uncertainty_threshold=None,
    )
    energies = charge_calc.compute_energy(charged)["energy"]
    assert list(energies) == pytest.approx([-100.0, 0.0, 200.0])

    spun = []
    for spin in (1, 2, 5):
        structure = atoms.copy()
        structure.info["spin"] = spin
        spun.append(structure)

    spin_calc = MetatomicCalculator(
        _spin_energy_model(),
        check_consistency=True,
        uncertainty_threshold=None,
    )
    energies = spin_calc.compute_energy(spun)["energy"]
    assert list(energies) == pytest.approx([10.0, 20.0, 50.0])


def test_compute_energy_raises_for_unknown_requested_input(atoms):
    """Missing requested inputs must raise instead of silently using model defaults."""

    class UnknownInputModel(torch.nn.Module):
        _requested_inputs: Dict[str, ModelOutput]

        def __init__(self):
            super().__init__()
            self._requested_inputs = {
                "not_an_ase_quantity": ModelOutput(unit="", sample_kind="system"),
            }

        def requested_inputs(self) -> Dict[str, ModelOutput]:
            return self._requested_inputs

        def forward(
            self,
            systems: List[System],
            outputs: Dict[str, ModelOutput],
            selected_atoms: Optional[Labels] = None,
        ) -> Dict[str, TensorMap]:
            device = systems[0].positions.device
            block = TensorBlock(
                values=torch.zeros((1, 1), dtype=torch.float64, device=device),
                samples=Labels("system", torch.tensor([[0]], device=device)),
                components=torch.jit.annotate(List[Labels], []),
                properties=Labels("energy", torch.tensor([[0]], device=device)),
            )
            return {
                "energy": TensorMap(
                    Labels("_", torch.tensor([[0]], device=device)), [block]
                )
            }

    capabilities = LegacyModelCapabilities(
        outputs={"energy": ModelOutput(sample_kind="system", unit="eV")},
        atomic_types=[28],
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
        length_unit="Angstrom",
    )
    model = AtomisticModel(UnknownInputModel().eval(), ModelMetadata(), capabilities)
    calculator = MetatomicCalculator(model, check_consistency=True)

    match = (
        "The model requested 'not_an_ase_quantity', which is not available in `ase`."
    )
    with pytest.raises(ValueError, match=match):
        calculator.compute_energy(atoms)


@pytest.mark.parametrize("device,dtype", ALL_DEVICE_DTYPE)
def test_mixed_pbc(model, device, dtype):
    """Test that the calculator works on a mixed-PBC system"""
    atoms = ase.build.fcc111("Ni", size=(2, 2, 3), vacuum=10.0)
    atoms.set_pbc((True, True, False))

    model = _set_model_dtype(model, dtype)

    atoms.calc = MetatomicCalculator(
        model,
        check_consistency=True,
        uncertainty_threshold=None,
        device=device,
    )
    atoms.get_potential_energy()
    atoms.get_forces()
