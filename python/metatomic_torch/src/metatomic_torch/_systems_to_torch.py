from typing import List, Optional, Union

import torch

from metatomic import IntoSystem, unit_conversion_factor
from metatomic._systems_from import _system_arrays

from . import System


def systems_to_torch(
    systems: Union[IntoSystem, List[IntoSystem]],
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    positions_requires_grad: bool = False,
    cell_requires_grad: bool = False,
) -> Union[System, List[System]]:
    """Converts a system or a list of systems into a
    :py:class:`metatomic_torch.System` or a list of such objects. Positions and
    cell are converted to Angstrom.

    .. seealso::

        :py:func:`metatomic.systems_from` does the same conversion for
        :py:class:`metatomic.System`.

    :param: systems: The system or list of systems to convert.
    :param: dtype: The dtype of the output tensors. If ``None``, the default dtype is
        used.
    :param: device: The device of the output tensors. If ``None``, the default device is
        used.
    :param: positions_requires_grad: Whether the positions tensors of the outputs should
        require gradients.
    :param: cell_requires_grad: Whether the cell tensors of the outputs should require
        gradients.

    :return: The converted system or list of systems.
    """

    if isinstance(systems, list):
        return [
            _system_to_torch(
                system, dtype, device, positions_requires_grad, cell_requires_grad
            )
            for system in systems
        ]
    else:
        return _system_to_torch(
            systems, dtype, device, positions_requires_grad, cell_requires_grad
        )


def _system_to_torch(
    system: IntoSystem,
    dtype: Optional[torch.dtype],
    device: Optional[torch.device],
    positions_requires_grad: bool,
    cell_requires_grad: bool,
) -> System:
    types, positions, cell, pbc, length_unit = _system_arrays(system)

    # metatomic_torch.System has no length unit, so always use angstrom
    factor = unit_conversion_factor(length_unit, "angstrom")
    positions = positions * factor
    cell = cell * factor

    if dtype is None:
        # use the torch default instead of the dtype of the numpy arrays
        dtype = torch.get_default_dtype()

    positions = torch.tensor(
        positions,
        requires_grad=positions_requires_grad,
        dtype=dtype,
        device=device,
    )

    cell = torch.tensor(
        cell,
        requires_grad=cell_requires_grad,
        dtype=dtype,
        device=device,
    )

    pbc = torch.tensor(pbc, dtype=torch.bool, device=device)

    types = torch.tensor(types, dtype=torch.int32, device=device)

    return System(types=types, positions=positions, cell=cell, pbc=pbc)
