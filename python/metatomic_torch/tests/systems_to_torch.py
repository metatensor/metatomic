import ase
import numpy as np
import pytest
import torch

from metatomic_torch import systems_to_torch

from ._tests_utils import can_use_mps_backend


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
    with pytest.warns(UserWarning, match=message) as record:
        system = systems_to_torch(atoms)

    # the warning points to the code calling systems_to_torch
    assert record[0].filename == __file__

    with pytest.warns(UserWarning, match=message) as record:
        systems_to_torch([atoms])

    assert record[0].filename == __file__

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
