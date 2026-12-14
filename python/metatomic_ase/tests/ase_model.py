import ase.build
import ase.calculators.emt
import numpy as np
import pytest
from metatensor import Labels

from metatomic import Quantity, System, execute_model, unit_conversion_factor
from metatomic_ase import ASEModel


def _system(atoms, length_unit="angstrom"):
    conversion = unit_conversion_factor("angstrom", length_unit)

    return System(
        types=atoms.numbers.astype(np.int32),
        positions=atoms.positions * conversion,
        cell=atoms.cell.array * conversion,
        pbc=atoms.pbc,
        length_unit=length_unit,
    )


def _periodic_copper():
    atoms = ase.build.bulk("Cu", cubic=True) * (2, 2, 2)
    atoms.rattle(stdev=0.05, seed=0)
    return atoms


def test_capabilities_and_metadata():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29, 79])

    capabilities = model.capabilities()
    assert capabilities.atomic_types == [29, 79]
    assert capabilities.interaction_range == float("inf")
    assert capabilities.length_unit == "angstrom"

    energy, atomic_energy = capabilities.outputs
    assert energy.name == "energy"
    assert energy.sample_kind == "system"
    assert energy.gradients == ["positions", "strain"]
    assert atomic_energy.name == "energy"
    assert atomic_energy.sample_kind == "atom"
    assert atomic_energy.gradients == []

    assert model.metadata().name == "ASE calculator (EMT)"
    assert model.requested_pair_lists(capabilities.outputs) == []
    assert model.requested_inputs(capabilities.outputs) == []


def test_calculator_properties():
    calculator = ase.calculators.emt.EMT()

    # outputs and gradients follow what the calculator implements
    calculator.implemented_properties = ["energy"]
    model = ASEModel(calculator, atomic_types=[29])

    (energy,) = model.capabilities().outputs
    assert energy.sample_kind == "system"
    assert energy.gradients == []

    calculator.implemented_properties = ["forces"]
    message = "the EMT calculator can not compute energies"
    with pytest.raises(ValueError, match=message):
        ASEModel(calculator, atomic_types=[29])


def test_energy_forces_stress():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    first = _periodic_copper()
    second = _periodic_copper()
    second.rattle(stdev=0.05, seed=1)

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )

    outputs = execute_model(
        model,
        [_system(first), _system(second)],
        [request],
        check_consistency=True,
    )

    block = outputs[0].block()
    positions_gradient = block.gradient("positions")

    assert positions_gradient.samples.names == ["sample", "system", "atom"]

    for system_i, atoms in enumerate([first, second]):
        atoms.calc = ase.calculators.emt.EMT()

        assert np.allclose(block.values[system_i, 0], atoms.get_potential_energy())

        in_system = positions_gradient.samples.column("system") == system_i
        assert np.allclose(
            -positions_gradient.values[in_system, :, 0],
            atoms.get_forces(),
        )


def test_atomic_energies():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    first = _periodic_copper()
    second = _periodic_copper()
    second.rattle(stdev=0.05, seed=1)

    energy = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=[],
    )

    atomic_energy = Quantity(
        name="energy",
        unit="eV",
        sample_kind="atom",
        gradients=[],
    )

    outputs = execute_model(
        model,
        [_system(first), _system(second)],
        [energy, atomic_energy],
        check_consistency=True,
    )

    energies = outputs[0].block().values[:, 0]
    atomic_block = outputs[1].block()

    assert atomic_block.samples.names == ["system", "atom"]

    for system_i, atoms in enumerate([first, second]):
        atoms.calc = ase.calculators.emt.EMT()

        in_system = atomic_block.samples.column("system") == system_i
        atomic_energies = atomic_block.values[in_system, 0]

        assert np.allclose(atomic_energies, atoms.get_potential_energies())
        assert np.allclose(atomic_energies.sum(), energies[system_i])


def _strained_energy(atoms, strain):
    deformation = np.eye(3) + strain

    deformed = atoms.copy()
    deformed.set_cell(atoms.cell.array @ deformation)
    deformed.positions = atoms.positions @ deformation
    deformed.calc = ase.calculators.emt.EMT()

    return deformed.get_potential_energy()


def test_strain_gradient():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["strain"],
    )

    atoms = _periodic_copper()
    outputs = execute_model(model, [_system(atoms)], [request], check_consistency=True)
    strain_gradient = outputs[0].block().gradient("strain").values[0, :, :, 0]

    # finite differences of the energy, with the system deformed as r -> r (1 + strain)
    step = 1e-6
    finite_differences = np.zeros((3, 3))
    for xyz_1 in range(3):
        for xyz_2 in range(3):
            strain = np.zeros((3, 3))
            strain[xyz_1, xyz_2] = step

            energy_plus = _strained_energy(atoms, strain)
            energy_minus = _strained_energy(atoms, -strain)
            finite_differences[xyz_1, xyz_2] = (energy_plus - energy_minus) / (2 * step)

    assert np.allclose(strain_gradient, finite_differences, atol=1e-6)


def test_no_systems():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    energy = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )

    atomic_energy = Quantity(
        name="energy",
        unit="eV",
        sample_kind="atom",
        gradients=[],
    )

    outputs = execute_model(
        model,
        [],
        [energy, atomic_energy],
        check_consistency=True,
    )

    block = outputs[0].block()
    assert block.values.shape == (0, 1)
    assert block.gradient("positions").values.shape == (0, 3, 1)
    assert block.gradient("strain").values.shape == (0, 3, 3, 1)

    assert outputs[1].block().values.shape == (0, 1)


def test_unit_conversion():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    atoms = _periodic_copper()
    atoms.calc = ase.calculators.emt.EMT()

    request = Quantity(
        name="energy",
        unit="kJ/mol",
        sample_kind="system",
        gradients=["positions"],
    )

    outputs = execute_model(
        model,
        [_system(atoms, length_unit="nm")],
        [request],
        check_consistency=True,
    )

    block = outputs[0].block()

    energy_conversion = unit_conversion_factor("eV", "kJ/mol")
    forces_conversion = unit_conversion_factor("eV/angstrom", "kJ/mol/nm")

    assert np.allclose(
        block.values[0, 0],
        atoms.get_potential_energy() * energy_conversion,
    )

    assert np.allclose(
        -block.gradient("positions").values[:, :, 0],
        atoms.get_forces() * forces_conversion,
    )


def test_non_periodic():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    atoms = ase.build.bulk("Cu", cubic=True)
    atoms.pbc = False
    atoms.cell = np.zeros((3, 3))
    atoms.rattle(stdev=0.05, seed=0)

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions"],
    )

    outputs = execute_model(model, [_system(atoms)], [request], check_consistency=True)
    block = outputs[0].block()

    atoms.calc = ase.calculators.emt.EMT()
    assert np.allclose(block.values[0, 0], atoms.get_potential_energy())
    assert np.allclose(
        -block.gradient("positions").values[:, :, 0],
        atoms.get_forces(),
    )

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["strain"],
    )

    message = (
        "ASEModel can only compute the strain gradient of systems periodic in all "
        "three directions"
    )
    with pytest.raises(ValueError, match=message):
        execute_model(model, [_system(atoms)], [request])


def test_selected_atoms():
    model = ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])

    request = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=[],
    )

    selected_atoms = Labels(["system", "atom"], np.array([[0, 0]], dtype=np.int32))

    message = "ASEModel does not support selected_atoms"
    with pytest.raises(ValueError, match=message):
        execute_model(
            model,
            [_system(_periodic_copper())],
            [request],
            selected_atoms=selected_atoms,
        )
