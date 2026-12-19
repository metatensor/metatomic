import ase
import numpy as np
import pytest
import torch

from metatomic_torch import systems_to_torch

from ._tests_utils import can_use_mps_backend


try:
    import pyscf.pbc.gto

    HAS_PYSCF = True
except ImportError:
    HAS_PYSCF = False


def test_ase_to_torch():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        cell=4 * np.eye(3),
        pbc=[True, True, True],
    )

    system = systems_to_torch(
        atoms,
        dtype=torch.float64,
        positions_requires_grad=True,
    )

    assert isinstance(system, torch.ScriptObject)
    assert system.length_unit == "angstrom"
    assert torch.all(system.types == torch.tensor([6, 8]))

    expected_positions = torch.tensor([(0, 0, 0), (0, 0, 2)], dtype=torch.float64)
    assert torch.all(system.positions == expected_positions)
    assert system.positions.requires_grad

    assert torch.all(system.cell == 4 * torch.eye(3, dtype=torch.float64))
    assert not system.cell.requires_grad
    assert torch.all(system.pbc)

    systems = systems_to_torch([atoms, atoms])
    assert len(systems) == 2
    assert isinstance(systems[1], torch.ScriptObject)


def test_ase_cell_without_pbc():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        cell=4 * np.eye(3),
        pbc=[False, False, False],
    )

    message = "The corresponding cell vectors will be set to zero."
    with pytest.warns(UserWarning, match=message):
        system = systems_to_torch(atoms)

    with pytest.warns(UserWarning, match=message):
        systems_to_torch([atoms])

    assert torch.all(system.cell == 0)


def test_dtype_device_and_gradients():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        cell=4 * np.eye(3),
        pbc=[True, True, True],
    )

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    if can_use_mps_backend():
        devices.append(torch.device("mps"))

    for device in devices:
        # MPS does not support float64
        system = systems_to_torch(
            atoms,
            dtype=torch.float32,
            device=device,
            positions_requires_grad=True,
            cell_requires_grad=True,
        )

        assert system.device.type == device.type
        assert system.positions.dtype == torch.float32
        assert system.types.device.type == device.type
        assert system.pbc.device.type == device.type

        assert system.positions.requires_grad
        assert system.cell.requires_grad

        system.positions.sum().backward()
        assert torch.all(system.positions.grad == 1)

    system = systems_to_torch(atoms)
    assert system.positions.dtype == torch.get_default_dtype()


@pytest.mark.skipif(not HAS_PYSCF, reason="requires pyscf")
def test_pyscf_length_unit():
    cell = pyscf.pbc.gto.Cell(verbose=0)
    cell.atom = "He 1 1 1"
    cell.a = np.eye(3) * 4.0
    cell.basis = "sto-3g"
    cell.unit = "Angstrom"
    cell.build()

    # pyscf works in Bohr, so the system stays in Bohr
    system = systems_to_torch(cell, dtype=torch.float64)
    assert system.length_unit == "bohr"

    expected_positions = torch.tensor(cell.atom_coords(), dtype=torch.float64)
    assert torch.allclose(system.positions, expected_positions)

    expected_cell = torch.tensor(cell.lattice_vectors(), dtype=torch.float64)
    assert torch.allclose(system.cell, expected_cell)
