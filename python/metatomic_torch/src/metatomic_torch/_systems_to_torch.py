from typing import List, Optional, Union

import torch

from metatomic import IntoSystem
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
    :py:class:`metatomic_torch.System` or a list of such objects.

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
        # a list comprehension adds a stack frame before python 3.12
        converted = []
        for system in systems:
            converted.append(
                _system_to_torch(
                    system, dtype, device, positions_requires_grad, cell_requires_grad
                )
            )
        return converted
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
    types, positions, cell, pbc = _system_arrays(system)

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
