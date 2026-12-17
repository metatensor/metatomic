import itertools

import numpy as np
import pytest
import torch
from metatensor import Labels, TensorBlock

import metatomic as mta
from metatomic import PairListOptions, Quantity, System, execute_model, load_model

from .lennard_jones import compute_pairs


CUTOFF = 3.4
SIGMA = 1.5
EPSILON = 23.0


def make_system(positions, cell, pbc, pairs_samples):
    """
    Create a system with torch arrays, where the pair vectors for the pairs in
    ``pairs_samples`` are computed from ``positions`` and ``cell``.
    """
    samples = torch.tensor(pairs_samples, dtype=torch.int32)
    shifts = samples[:, 2:].to(positions.dtype)
    vectors = (
        positions[samples[:, 1]] - positions[samples[:, 0]] + shifts @ cell
    ).detach()

    system = System(
        torch.full((len(positions),), 12, dtype=torch.int32),
        positions,
        cell,
        torch.tensor(pbc),
        length_unit="angstrom",
    )

    system.add_pairs(
        PairListOptions(cutoff=CUTOFF, full_list=False, strict=False),
        TensorBlock(
            values=vectors.reshape(-1, 3, 1),
            samples=Labels(
                [
                    "first_atom",
                    "second_atom",
                    "cell_shift_a",
                    "cell_shift_b",
                    "cell_shift_c",
                ],
                samples,
                assume_unique=True,
            ),
            components=[Labels.range("xyz", 3, array_backend="torch")],
            properties=Labels.range("distance", 1, array_backend="torch"),
        ),
    )

    return system


@pytest.fixture(scope="module")
def model():
    # Use a model defined in C++, the same way an external model would be used by
    # a simulation engine based on torch
    mta.load_plugin(mta.testing.plugin_path("lj"))
    options = {
        "sigma": str(SIGMA),
        "epsilon": str(EPSILON),
        "atomic_type": "12",
        "cutoff": str(CUTOFF),
        "length_unit": "angstrom",
        "energy_unit": "eV",
    }
    return load_model("metatomic-lj-model", options)


@pytest.fixture
def periodic():
    positions = 1.8 * np.array(
        list(itertools.product(range(2), repeat=3)), dtype=np.float64
    ) + 0.1 * np.random.default_rng(0).standard_normal((8, 3))
    cell = 3.6 * np.eye(3) + 0.05 * np.random.default_rng(1).standard_normal((3, 3))
    pbc = [True, True, True]
    pairs, _ = compute_pairs(positions, cell, pbc)
    return torch.tensor(positions), torch.tensor(cell), pbc, pairs


@pytest.fixture
def cluster():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.0, 1.7, 0.2], [5.0, 5.0, 5.0]],
        dtype=np.float64,
    )
    cell = np.zeros((3, 3))
    pbc = [False, False, False]
    pairs, _ = compute_pairs(positions, cell, pbc)
    return torch.tensor(positions), torch.tensor(cell), pbc, pairs


def explicit_gradients(model, system):
    output = Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    block = execute_model(model, [system], [output])[0].block()
    return (
        block.gradient("positions").values.reshape(-1, 3),
        block.gradient("strain").values.reshape(3, 3),
    )


def test_forces(model, periodic):
    request = Quantity(name="energy", unit="eV", sample_kind="system")
    positions, cell, pbc, pairs = periodic

    reference = make_system(positions, cell, pbc, pairs)
    expected_positions, _ = explicit_gradients(model, reference)

    positions = positions.clone().requires_grad_(True)
    system = make_system(positions, cell, pbc, pairs)
    energy = execute_model(model, [system], [request])[0].block().values
    assert energy.requires_grad

    # gradients only requested for autograd are not part of the output
    assert execute_model(model, [system], [request])[0].block().gradients_list() == []

    energy.sum().backward()
    torch.testing.assert_close(positions.grad, expected_positions)


def test_strain(model, periodic):
    request = Quantity(name="energy", unit="eV", sample_kind="system")
    positions, cell, pbc, pairs = periodic

    reference = make_system(positions, cell, pbc, pairs)
    _, expected_strain = explicit_gradients(model, reference)

    # computing the stress by applying a strain to positions and cell should give
    # the same result as the explicit strain gradients
    strain = torch.eye(3, dtype=torch.float64, requires_grad=True)
    system = make_system(positions @ strain, cell @ strain, pbc, pairs)
    energy = execute_model(model, [system], [request])[0].block().values

    (strain_grad,) = torch.autograd.grad(energy.sum(), strain)
    torch.testing.assert_close(strain_grad, expected_strain)


def test_gradcheck(model, periodic):
    request = Quantity(name="energy", unit="eV", sample_kind="system")
    _, _, pbc, pairs = periodic

    def energy(positions, cell):
        system = make_system(positions, cell, pbc, pairs)
        return execute_model(model, [system], [request])[0].block().values

    positions, cell, _, _ = periodic
    positions.requires_grad_(True)
    cell.requires_grad_(True)
    assert torch.autograd.gradcheck(energy, (positions, cell))


def test_multiple_systems(model, periodic, cluster):
    request = Quantity(name="energy", unit="eV", sample_kind="system")

    inputs = []
    systems = []
    for positions, cell, pbc, pairs in [periodic, cluster, periodic]:
        positions = positions.clone().requires_grad_(True)
        cell = cell.clone().requires_grad_(True)
        inputs.append((positions, cell, pbc, pairs))
        systems.append(make_system(positions, cell, pbc, pairs))

    energies = execute_model(model, systems, [request])[0].block().values
    assert energies.shape == (3, 1)

    # use different weights for the systems to check that the gradients are
    # attributed to the right system
    weights = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64)
    (energies * weights).sum().backward()

    for weight, (positions, cell, pbc, pairs) in zip(weights, inputs, strict=True):
        reference = make_system(positions.detach(), cell.detach(), pbc, pairs)
        expected_positions, _ = explicit_gradients(model, reference)
        torch.testing.assert_close(positions.grad, weight * expected_positions)

    # the second and third systems are the same, with different weights
    torch.testing.assert_close(inputs[2][1].grad, 3.0 * inputs[0][1].grad)
    # non-periodic directions do not contribute to the cell gradients
    torch.testing.assert_close(
        inputs[1][1].grad, torch.zeros(3, 3, dtype=torch.float64)
    )


def test_selected_atoms(model, periodic):
    request = Quantity(name="energy", unit="eV", sample_kind="system")
    positions, cell, pbc, pairs = periodic
    selected_atoms = Labels(["system", "atom"], np.array([[0, 1], [0, 3], [0, 4]]))

    output = Quantity(
        name="energy", unit="eV", sample_kind="system", gradients=["positions"]
    )
    reference = make_system(positions, cell, pbc, pairs)
    block = execute_model(model, [reference], [output], selected_atoms=selected_atoms)
    expected = block[0].block().gradient("positions").values.reshape(-1, 3)

    positions = positions.clone().requires_grad_(True)
    system = make_system(positions, cell, pbc, pairs)
    energy = execute_model(model, [system], [request], selected_atoms=selected_atoms)
    energy[0].block().values.sum().backward()

    torch.testing.assert_close(positions.grad, expected)


def test_explicit_gradients_are_kept(model, periodic):
    positions, cell, pbc, pairs = periodic

    positions = positions.clone().requires_grad_(True)
    system = make_system(positions, cell, pbc, pairs)

    output = Quantity(
        name="energy", unit="eV", sample_kind="system", gradients=["positions"]
    )
    block = execute_model(model, [system], [output])[0].block()
    assert block.gradients_list() == ["positions"]
    assert not block.gradient("positions").values.requires_grad

    block.values.sum().backward()
    torch.testing.assert_close(
        positions.grad, block.gradient("positions").values.reshape(-1, 3)
    )


def test_no_gradients(model, periodic):
    positions, cell, pbc, pairs = periodic

    positions = positions.clone().requires_grad_(True)
    system = make_system(positions, cell, pbc, pairs)

    # the model does not compute gradients for per-atom energies
    per_system = Quantity(name="energy", unit="eV", sample_kind="system")
    per_atom = Quantity(name="energy", unit="eV", sample_kind="atom")
    message = (
        "the model can not compute the gradients of 'energy' with respect to "
        "positions, which are required when positions and/or cell of the systems "
        "have `requires_grad=True`"
    )
    with pytest.raises(ValueError, match=message):
        execute_model(model, [system], [per_system, per_atom])

    # this is fine when gradients are disabled
    with torch.no_grad():
        energy, _ = execute_model(model, [system], [per_system, per_atom])
    assert not energy.block().values.requires_grad

    # or when the inputs do not require gradients
    system = make_system(positions.detach(), cell, pbc, pairs)
    energy, _ = execute_model(model, [system], [per_system, per_atom])
    assert not energy.block().values.requires_grad


def test_double_backward(model, periodic):
    request = Quantity(name="energy", unit="eV", sample_kind="system")
    positions, cell, pbc, pairs = periodic

    positions = positions.clone().requires_grad_(True)
    system = make_system(positions, cell, pbc, pairs)
    energy = execute_model(model, [system], [request])[0].block().values

    # the model only provides first derivatives, so the forces are not part of the
    # computational graph, even with `create_graph=True`
    (forces,) = torch.autograd.grad(energy.sum(), positions, create_graph=True)
    assert not forces.requires_grad

    message = "element 0 of tensors does not require grad and does not have a grad_fn"
    with pytest.raises(RuntimeError, match=message):
        forces.sum().backward()


def test_invalid_cell(model, periodic):
    request = Quantity(name="energy", unit="eV", sample_kind="system")
    positions, _, pbc, pairs = periodic

    # the first two cell vectors are the same
    cell = torch.tensor(
        [[3.6, 0.0, 0.0], [3.6, 0.0, 0.0], [0.0, 0.0, 3.6]],
        dtype=torch.float64,
        requires_grad=True,
    )
    system = make_system(positions, cell, pbc, pairs)

    message = (
        "the cell of system 0 is invalid: the cell vectors along periodic directions "
        "must be linearly independent to compute gradients with respect to the cell"
    )
    with pytest.raises(ValueError, match=message):
        execute_model(model, [system], [request])

    # this is fine if the cell does not require gradients
    system = make_system(positions, cell.detach(), pbc, pairs)
    execute_model(model, [system], [request])
