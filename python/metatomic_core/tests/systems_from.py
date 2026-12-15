import warnings

import ase
import chemfiles
import numpy as np
import pytest
import torch

from metatomic import IntoSystem, System, systems_from
from metatomic._systems_from import _CHEMFILES_NON_ELEMENT_TYPES_CACHE


try:
    import pyscf.data.nist
    import pyscf.gto
    import pyscf.pbc.gto

    HAS_PYSCF = True
except ImportError:
    HAS_PYSCF = False


def test_ase_periodic():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        cell=4 * np.eye(3),
        pbc=[True, True, True],
    )

    system = systems_from(atoms)

    assert isinstance(system, System)
    assert system.arrays_backend == "numpy"
    assert system.length_unit == "angstrom"

    assert system.types.dtype == np.int32
    assert np.all(system.types == [6, 8])

    assert system.positions.dtype == np.float64
    assert np.all(system.positions == [(0, 0, 0), (0, 0, 2)])

    assert system.cell.dtype == np.float64
    assert np.all(system.cell == 4 * np.eye(3))

    assert system.pbc.dtype == bool
    assert np.all(system.pbc == [True, True, True])

    systems = systems_from([atoms, atoms])
    assert len(systems) == 2
    assert all(isinstance(system, System) for system in systems)


def test_ase_non_periodic():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        pbc=[False, False, False],
    )

    system = systems_from(atoms)

    assert np.all(system.cell == 0)
    assert np.all(system.pbc == [False, False, False])


def test_ase_cell_without_pbc():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        cell=4 * np.eye(3),
        pbc=[False, False, True],
    )

    message = (
        "A conversion to `System` was requested for an `ase.Atoms` object with one "
        "or more non-zero cell vectors but where the corresponding boundary conditions "
        "are set to `False`. The corresponding cell vectors will be set to zero."
    )
    with pytest.warns(UserWarning, match=message) as record:
        system = systems_from(atoms)

    # the warning points to the code calling systems_from
    assert record[0].filename == __file__

    with pytest.warns(UserWarning, match=message):
        systems_from([atoms])

    assert np.all(system.cell[0] == 0)
    assert np.all(system.cell[1] == 0)
    assert np.all(system.cell[2] == [0, 0, 4])

    # a zero cell vector on a periodic axis is not what the warning describes
    atoms.cell = np.diag([4.0, 4.0, 0.0])
    atoms.pbc = [True, True, True]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        systems_from(atoms)


def test_torch_backend():
    atoms = ase.Atoms(
        "CO",
        positions=[(0, 0, 0), (0, 0, 2)],
        cell=4 * np.eye(3),
        pbc=[True, True, True],
    )

    system = systems_from(atoms, arrays_backend="torch")

    assert system.arrays_backend == "torch"
    assert system.types.dtype == torch.int32
    assert system.positions.dtype == torch.float64
    assert system.cell.dtype == torch.float64
    assert system.pbc.dtype == torch.bool

    assert torch.all(system.types == torch.tensor([6, 8], dtype=torch.int32))
    assert torch.all(system.cell == 4 * torch.eye(3, dtype=torch.float64))

    system = system.to(dtype=torch.float32)
    assert system.positions.dtype == torch.float32


def test_chemfiles_periodic():
    frame = chemfiles.Frame()
    frame.add_atom(chemfiles.Atom("O"), (0, 0, 0))
    frame.add_atom(chemfiles.Atom("H"), (0, 0, 1))
    frame.add_atom(chemfiles.Atom("H"), (0, 1, 0))
    frame.cell = chemfiles.UnitCell((10.0, 11.0, 12.0), (80.0, 85.0, 95.0))

    system = systems_from(frame)

    assert isinstance(system, System)
    assert system.length_unit == "angstrom"
    assert np.all(system.types == [8, 1, 1])
    assert np.all(system.positions == [(0, 0, 0), (0, 0, 1), (0, 1, 0)])

    # chemfiles stores the cell vectors as columns
    expected_cell = np.array(frame.cell.matrix).T
    assert np.allclose(system.cell, expected_cell)
    assert np.all(system.pbc == [True, True, True])


def test_chemfiles_non_periodic():
    frame = chemfiles.Frame()
    frame.add_atom(chemfiles.Atom("C"), (1, 2, 3))

    system = systems_from(frame)

    assert np.all(system.cell == 0)
    assert np.all(system.pbc == [False, False, False])
    assert np.all(system.types == [6])


def test_chemfiles_non_element_types():
    _CHEMFILES_NON_ELEMENT_TYPES_CACHE.clear()

    frame = chemfiles.Frame()
    frame.add_atom(chemfiles.Atom("CH4"), (0, 0, 0))
    frame.add_atom(chemfiles.Atom("OW"), (1, 0, 0))
    frame.add_atom(chemfiles.Atom("C"), (2, 0, 0))
    frame.add_atom(chemfiles.Atom("CH4"), (3, 0, 0))

    system = systems_from(frame)

    # names outside the periodic table get ids from 120, one id per name
    assert np.all(system.types == [120, 121, 6, 120])

    _CHEMFILES_NON_ELEMENT_TYPES_CACHE.clear()


@pytest.mark.skipif(not HAS_PYSCF, reason="requires pyscf")
def test_pyscf_molecule():
    mol = pyscf.gto.M(
        atom="O 0 0 0; H 0 0 1; H 0 1 0",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )

    system = systems_from(mol)

    assert isinstance(system, System)
    assert system.length_unit == "bohr"
    assert np.all(system.types == [8, 1, 1])

    positions = np.array([(0, 0, 0), (0, 0, 1), (0, 1, 0)]) / pyscf.data.nist.BOHR
    assert np.allclose(system.positions, positions)
    assert np.all(system.cell == 0)
    assert np.all(system.pbc == [False, False, False])


@pytest.mark.skipif(not HAS_PYSCF, reason="requires pyscf")
def test_pyscf_ghost_atoms():
    mol = pyscf.gto.M(
        atom="O 0 0 0; ghost-H 0 0 1",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    system = systems_from(mol)

    # ghost atoms get the negative of the underlying element's atomic number
    assert np.all(system.types == [8, -1])

    mol = pyscf.gto.M(
        atom="He 0 0 0; X-He 0 0 1.5",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    system = systems_from(mol)
    assert np.all(system.types == [2, -2])


@pytest.mark.skipif(not HAS_PYSCF, reason="requires pyscf")
def test_pyscf_periodic_cell():
    cell = pyscf.pbc.gto.Cell(verbose=0)
    cell.atom = "He 0 0 0"
    cell.a = np.eye(3) * 4.0
    cell.basis = "sto-3g"
    cell.unit = "Angstrom"
    cell.build()

    system = systems_from(cell)

    assert system.length_unit == "bohr"
    assert np.allclose(system.cell, 4.0 / pyscf.data.nist.BOHR * np.eye(3))
    assert np.all(system.pbc == [True, True, True])

    cell.unit = "Bohr"
    cell.build()

    system = systems_from(cell)
    assert np.allclose(system.cell, 4.0 * np.eye(3))

    # a slab is periodic along the first two vectors, the third one is vacuum
    cell.a = np.diag([4.0, 4.0, 30.0])
    cell.dimension = 2
    cell.build()

    system = systems_from(cell)
    assert np.all(system.pbc == [True, True, False])
    assert np.allclose(system.cell, np.diag([4.0, 4.0, 0.0]))


@pytest.mark.skipif(not HAS_PYSCF, reason="requires pyscf")
def test_pyscf_pseudopotential_types():
    mol = pyscf.gto.M(
        atom="Si 0 0 0; Si 0 0 2.35",
        basis="gth-szv",
        pseudo="gth-pade",
        unit="Angstrom",
        verbose=0,
    )

    system = systems_from(mol)

    # atom_charges gives the valence charge here, but types are atomic numbers
    assert list(mol.atom_charges()) == [4, 4]
    assert np.all(system.types == [14, 14])


def test_unsupported_type():
    message = "can not convert object of type <class 'str'> to a `System`"
    with pytest.raises(ValueError, match=message):
        systems_from("not a system")


def test_into_system_module():
    assert IntoSystem.__module__ == "metatomic"
