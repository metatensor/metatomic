import warnings
from typing import Optional, Union

import numpy as np

from ._system import System


try:
    import ase

    HAS_ASE = True
except ImportError:
    HAS_ASE = False


try:
    import chemfiles

    HAS_CHEMFILES = True
except ImportError:
    HAS_CHEMFILES = False


try:
    import pyscf
    import pyscf.data.elements
    import pyscf.data.nist
    import pyscf.gto.mole

    HAS_PYSCF = True
except ImportError:
    HAS_PYSCF = False

if HAS_PYSCF:
    _PYSCF_SYSTEM_TYPES = (pyscf.gto.mole.Mole,)
    _PYSCF_CELL_TYPE = None
    try:
        # pyscf.pbc is not loaded by import pyscf, and Cell is not a Mole subclass
        import pyscf.pbc.gto.cell

        _PYSCF_CELL_TYPE = pyscf.pbc.gto.cell.Cell
        _PYSCF_SYSTEM_TYPES = _PYSCF_SYSTEM_TYPES + (_PYSCF_CELL_TYPE,)
    except ImportError:
        pass


class IntoSystem:
    """
    A type that can be converted into a :py:class:`metatomic.System` with
    :py:func:`metatomic.systems_from`, or into a
    :py:class:`metatomic_torch.System` with
    :py:func:`metatomic_torch.systems_to_torch`.

    This is an abstract class that is used to indicate a class whose objects can be
    converted into a system. The supported types are :py:class:`ase.Atoms`,
    :py:class:`chemfiles.Frame`, :py:class:`pyscf.gto.mole.Mole` and
    :py:class:`pyscf.pbc.gto.cell.Cell`.

    Positions and cell are always converted to Angstrom.

    Atomic types are the atomic numbers of the elements. With chemfiles, atom
    types outside the periodic table, such as ``CH4`` or ``OW`` in coarse-grained
    force fields, get ids starting at 120 in the order they are first seen. With
    PySCF, ghost atoms get the negative atomic number of their element.
    """


def systems_from(
    systems: Union[IntoSystem, list[IntoSystem]],
    arrays_backend: Optional[str] = None,
) -> Union[System, list[System]]:
    """
    Converts a system or a list of systems from another library into a
    :py:class:`metatomic.System` or a list of such objects.

    The resulting systems use ``"angstrom"`` as their
    :py:attr:`System.length_unit`, with ``float64`` positions and cell. Use
    :py:meth:`System.to` to move them to another dtype or device afterwards.

    >>> import ase
    >>> from metatomic import systems_from
    >>> atoms = ase.Atoms("CO", positions=[(0, 0, 0), (0, 0, 1.1)])
    >>> system = systems_from(atoms)
    >>> system.types
    array([6, 8], dtype=int32)
    >>> system.length_unit
    'angstrom'

    :param systems: The system or list of systems to convert.
    :param arrays_backend: The arrays backend of the output systems, see
        :py:attr:`System.arrays_backend`. If ``None``, the arrays are numpy
        arrays.

    :return: The converted system or list of systems.
    """

    if isinstance(systems, list):
        # a list comprehension adds a stack frame before python 3.12
        converted = []
        for system in systems:
            converted.append(_system_from(system, arrays_backend))
        return converted
    else:
        return _system_from(systems, arrays_backend)


def _system_from(system: IntoSystem, arrays_backend: Optional[str]) -> System:
    types, positions, cell, pbc = _system_arrays(system)

    return System(
        types=types,
        positions=positions,
        cell=cell,
        pbc=pbc,
        length_unit="angstrom",
        arrays_backend=arrays_backend,
    )


# also used by metatomic_torch.systems_to_torch
def _system_arrays(system: IntoSystem):
    if HAS_ASE and isinstance(system, ase.Atoms):
        return _ase_arrays(system)
    elif HAS_CHEMFILES and isinstance(system, chemfiles.Frame):
        return _chemfiles_arrays(system)
    elif HAS_PYSCF and isinstance(system, _PYSCF_SYSTEM_TYPES):
        return _pyscf_arrays(system)
    else:
        raise ValueError(f"can not convert object of type {type(system)} to a `System`")


def _ase_arrays(system: "ase.Atoms"):
    cell_vectors_are_not_zero = np.any(system.cell != 0, axis=1)
    if not np.all(cell_vectors_are_not_zero == system.pbc):
        # point the warning at the code calling systems_from or systems_to_torch
        warnings.warn(
            "A conversion to `System` was requested for an `ase.Atoms` object "
            "with one or more non-zero cell vectors but where the corresponding "
            "boundary conditions are set to `False`. "
            "The corresponding cell vectors will be set to zero.",
            stacklevel=5,
        )

    cell = np.zeros((3, 3), dtype=np.float64)
    cell[system.pbc] = system.cell[system.pbc]

    types = np.array(system.numbers, dtype=np.int32)
    positions = np.array(system.positions, dtype=np.float64)
    pbc = np.array(system.pbc, dtype=bool)

    return types, positions, cell, pbc


# ids for chemfiles types outside the periodic table, starting at 120
_CHEMFILES_NON_ELEMENT_TYPES_CACHE = {}


def _chemfiles_type_for_non_element(name: str) -> int:
    if name not in _CHEMFILES_NON_ELEMENT_TYPES_CACHE:
        _CHEMFILES_NON_ELEMENT_TYPES_CACHE[name] = 120 + len(
            _CHEMFILES_NON_ELEMENT_TYPES_CACHE
        )
    return _CHEMFILES_NON_ELEMENT_TYPES_CACHE[name]


def _chemfiles_arrays(system: "chemfiles.Frame"):
    types = np.zeros(len(system.atoms), dtype=np.int32)
    for i, atom in enumerate(system.atoms):
        if atom.atomic_number != 0:
            types[i] = atom.atomic_number
        else:
            # types like CH4 or OW in coarse-grained force fields have no element
            types[i] = _chemfiles_type_for_non_element(atom.type)

    # chemfiles stores the cell vectors as columns
    cell = np.array(system.cell.matrix.T, dtype=np.float64)

    # chemfiles has no periodic flags, so periodic axes are the non-zero cell vectors
    pbc = np.any(cell != 0, axis=1)

    positions = np.array(system.positions, dtype=np.float64)

    return types, positions, cell, pbc


# copied from pyscf/data/elements.py, where this function is private
def _std_symbol_without_ghost(symb_or_chg):
    if isinstance(symb_or_chg, str):
        symb_or_chg = str(symb_or_chg.upper())
        rawsymb = pyscf.data.elements._rm_digit(symb_or_chg)
        if rawsymb in pyscf.data.elements._ELEMENTS_UPPER:
            return pyscf.data.elements._ELEMENTS_UPPER[rawsymb]
        elif len(rawsymb) > 1 and (symb_or_chg[0] == "X" and symb_or_chg[:2] != "XE"):
            rawsymb = rawsymb[1:]  # Remove the prefix X
            return pyscf.data.elements._ELEMENTS_UPPER[rawsymb]
        elif len(rawsymb) > 5 and rawsymb[:5] == "GHOST":
            rawsymb = rawsymb[5:]  # Remove the prefix GHOST
            return pyscf.data.elements._ELEMENTS_UPPER[rawsymb]
        else:
            raise RuntimeError("Unsupported atom symbol %s" % symb_or_chg)
    else:
        return pyscf.data.elements.ELEMENTS[symb_or_chg]


def _pyscf_arrays(system: "pyscf.gto.mole.Mole"):
    # atom_charges gives the valence charge with pseudopotentials, so use the symbols
    types = np.array(
        [
            pyscf.data.elements.charge(_std_symbol_without_ghost(system.atom_symbol(i)))
            for i in range(system.natm)
        ],
        dtype=np.int32,
    )
    for i, nuclear_charge in enumerate(system.atom_charges()):
        if nuclear_charge == 0:
            # ghost atoms have no nucleus and get the negative atomic number
            types[i] = -types[i]

    # atom_coords() is always in Bohr
    positions = np.array(system.atom_coords(), dtype=np.float64) * pyscf.data.nist.BOHR

    is_periodic = _PYSCF_CELL_TYPE is not None and isinstance(system, _PYSCF_CELL_TYPE)
    if is_periodic:
        cell = np.array(system.a, dtype=np.float64)
        if system.unit[0].lower() != "a":
            # the cell is stored in the unit given to pyscf
            cell = cell * pyscf.data.nist.BOHR
        # periodic axes are the non-zero cell vectors, also in lower-dimensional cells
        pbc = np.any(cell != 0, axis=1)
    else:
        cell = np.zeros((3, 3), dtype=np.float64)
        pbc = np.array([False, False, False])

    return types, positions, cell, pbc
