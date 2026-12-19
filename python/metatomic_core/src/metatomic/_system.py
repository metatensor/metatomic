import ctypes
import json
import math
import sys
from collections.abc import Sequence
from typing import Optional

import numpy as np
from ctypes_dlpack import (
    DLPACK_FLAG_BITMASK_READ_ONLY,
    DLDataType,
    DLDevice,
    DLManagedTensorVersioned,
    DLPackArray,
    array_as_dlpack,
)
from metatensor import TensorBlock, TensorMap

from ._c_api import (
    c_uintptr_t,
    mta_string_t,
    mta_system_data_kind,
    mta_system_t,
    mts_block_t,
    mts_tensormap_t,
)
from ._c_lib import _get_library
from ._status import check_pointer
from ._utils import (
    f64_from_hex,
    hex_from_f64,
    string_from_mta,
    synchronize_torch_mps,
)


def _to_arguments_parse(args, dtype, device):
    """
    Parse the positional arguments to ``System.to``, which can be a dtype or a device
    in any order, following ``metatomic.torch.System.to``. Strings are interpreted as
    devices.
    """
    if len(args) > 2:
        raise ValueError(
            f"System.to takes at most 2 positional arguments, got {len(args)}"
        )

    # if torch is not already imported, the arguments can not be torch objects
    torch = sys.modules.get("torch")
    for positional in args:
        if isinstance(positional, str) or (
            torch is not None and isinstance(positional, torch.device)
        ):
            if device is not None:
                raise ValueError("can not give a device twice in System.to")
            device = positional
        elif torch is not None and isinstance(positional, torch.dtype):
            if dtype is not None:
                raise ValueError("can not give a dtype twice in System.to")
            dtype = positional
        else:
            # a lot of things can be converted to numpy dtypes, only accept numbers
            try:
                is_dtype = np.issubdtype(np.dtype(positional), np.number)
            except TypeError:
                is_dtype = False

            if not is_dtype:
                raise TypeError(f"unexpected type in System.to: {type(positional)}")
            positional = np.dtype(positional)

            if dtype is not None:
                raise ValueError("can not give a dtype twice in System.to")
            dtype = positional

    return dtype, device


def _check_string_list(values, context: str) -> list[str]:
    """
    Check that ``values`` is a list of strings, and return it as a new
    :py:class:`list`. ``context`` is used to build the error messages.
    """
    if not isinstance(values, list):
        raise ValueError(f"{context} must be an array")

    for value in values:
        if not isinstance(value, str):
            raise ValueError(f"{context} must be an array of strings")

    return list(values)


### ================================================================================ ###


class PairListOptions:
    """
    Options for the calculation of a pair list (also known as a neighbor list).

    A model declares the pair lists it needs with these options, and the engine running
    the model is then responsible for computing matching pair lists and attaching them
    to the systems given to the model.
    """

    def __init__(
        self,
        *,
        cutoff: float,
        full_list: bool,
        strict: bool = True,
        requested_by: Optional[Sequence[str]] = None,
    ):
        """
        :param cutoff: spherical cutoff radius for this pair list, in the length unit of
            the model
        :param full_list: should the pair list be a full list (containing both the pair
            ``i -> j`` and ``j -> i``) or a half list (containing only ``i -> j``)
        :param strict: does the list only contain pairs within the cutoff (``True``) or
            can it also contain pairs slightly beyond the cutoff (``False``)
        :param requested_by: list of strings describing who requested this pair list.
            More requests can be added later with :py:meth:`add_request`.
        """
        self.cutoff = cutoff
        self.full_list = full_list
        self.strict = strict

        if requested_by is None:
            requested_by = []
        elif isinstance(requested_by, str):
            raise TypeError(
                "requested_by must be a sequence of strings, not a single string"
            )

        self._requested_by = []
        for request in requested_by:
            self.add_request(request)

    @property
    def cutoff(self) -> float:
        """
        Spherical cutoff radius for this pair list, in the length unit of the model.
        """
        return self._cutoff

    @cutoff.setter
    def cutoff(self, value: float):
        cutoff = float(value)

        if not math.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError("cutoff must be a finite positive number")

        self._cutoff = cutoff

    @property
    def full_list(self) -> bool:
        """
        Should the pair list be a full list (containing both the pair ``i -> j`` and ``j
        -> i``) or a half list (containing only ``i -> j``)?
        """
        return self._full_list

    @full_list.setter
    def full_list(self, value: bool):
        self._full_list = bool(value)

    @property
    def strict(self) -> bool:
        """
        Does this list only contain pairs within the cutoff (``True``), or can it also
        contain pairs slightly beyond the cutoff (``False``)?
        """
        return self._strict

    @strict.setter
    def strict(self, value: bool):
        self._strict = bool(value)

    @property
    def requested_by(self) -> list[str]:
        """
        List of strings describing who requested this pair list.

        The returned list is a copy, use :py:meth:`add_request` to register a new
        request.
        """
        return list(self._requested_by)

    def add_request(self, request: str):
        """
        Add ``request`` to the list of entities requesting this pair list (see
        :py:attr:`requested_by`). Empty strings and duplicates are ignored.

        :param request: string describing who is requesting this pair list
        """
        request = str(request)
        if request != "" and request not in self._requested_by:
            self._requested_by.append(request)

    def to_dict(self) -> dict:
        """
        Convert this object to a JSON-compatible dictionary, following the
        :ref:`documented format <core-json-pair-options>`.
        """
        return {
            "type": "metatomic_pair_list_options",
            # store the bit pattern so the float round-trips exactly
            "cutoff": hex_from_f64(self.cutoff),
            "full_list": self.full_list,
            "strict": self.strict,
            "requested_by": self.requested_by,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PairListOptions":
        """
        Create a :py:class:`PairListOptions` from a JSON-compatible dictionary,
        following the :ref:`documented format <core-json-pair-options>`.

        :param data: dictionary containing the data, typically obtained by parsing JSON
            with :py:func:`json.loads`
        :raises ValueError: if the data does not match the expected format
        """
        if not isinstance(data, dict):
            raise ValueError(
                "invalid JSON data for PairListOptions, expected an object"
            )

        valid_keys = set(["type", "cutoff", "full_list", "strict", "requested_by"])
        for key in data.keys():
            if key not in valid_keys:
                raise ValueError(f"unexpected key '{key}' in JSON for PairListOptions")

        if data.get("type") != "metatomic_pair_list_options":
            raise ValueError(
                "'type' in JSON for PairListOptions must be "
                "'metatomic_pair_list_options'"
            )

        cutoff = f64_from_hex(
            data.get("cutoff"), "'cutoff' in JSON for PairListOptions"
        )
        if not math.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError(
                "'cutoff' in JSON for PairListOptions must be a finite positive number"
            )

        if not isinstance(data.get("full_list"), bool):
            raise ValueError(
                "'full_list' in JSON for PairListOptions must be a boolean"
            )

        if not isinstance(data.get("strict"), bool):
            raise ValueError("'strict' in JSON for PairListOptions must be a boolean")

        requested_by = []
        if "requested_by" in data:
            requested_by = _check_string_list(
                data["requested_by"], "'requested_by' in JSON for PairListOptions"
            )

        return cls(
            cutoff=cutoff,
            full_list=data["full_list"],
            strict=data["strict"],
            requested_by=requested_by,
        )

    def __repr__(self) -> str:
        return (
            f"PairListOptions(cutoff={self._cutoff}, full_list={self._full_list}, "
            f"strict={self._strict})"
        )

    def _comparison_key(self):
        # the `requested_by` list is intentionally left out: two requests with
        # the same parameters can be fulfilled by the same pair list, whoever
        # asked for them
        return (self._cutoff, self._full_list, self._strict)

    # `PairListOptions` are compared by cutoff first, then `full_list` and
    # finally `strict`; the `requested_by` list is ignored everywhere.

    def __eq__(self, other) -> bool:
        """
        Check if two :py:class:`PairListOptions` are equal.

        The ``requested_by`` list is ignored when checking for equality.
        """
        if not isinstance(other, PairListOptions):
            return NotImplemented
        return self._comparison_key() == other._comparison_key()

    def __ne__(self, other) -> bool:
        """
        Check if two :py:class:`PairListOptions` are different.

        The ``requested_by`` list is ignored when checking for equality.
        """
        if not isinstance(other, PairListOptions):
            return NotImplemented
        return self._comparison_key() != other._comparison_key()

    def __lt__(self, other) -> bool:
        """Check if this pair list sorts before ``other``"""
        if not isinstance(other, PairListOptions):
            return NotImplemented
        return self._comparison_key() < other._comparison_key()

    def __le__(self, other) -> bool:
        """Check if this pair list sorts before ``other`` or is equal to it"""
        if not isinstance(other, PairListOptions):
            return NotImplemented
        return self._comparison_key() <= other._comparison_key()

    def __gt__(self, other) -> bool:
        """Check if this pair list sorts after ``other``"""
        if not isinstance(other, PairListOptions):
            return NotImplemented
        return self._comparison_key() > other._comparison_key()

    def __ge__(self, other) -> bool:
        """Check if this pair list sorts after ``other`` or is equal to it"""
        if not isinstance(other, PairListOptions):
            return NotImplemented
        return self._comparison_key() >= other._comparison_key()

    def __hash__(self) -> int:
        return hash(self._comparison_key())


_ARRAYS_BACKENDS = ("dlpack", "numpy", "torch", "jax")


def _guess_arrays_backend(array) -> str:
    """Guess the arrays backend from a constructor argument, typically positions."""
    if isinstance(array, np.ndarray):
        return "numpy"

    try:
        import torch
    except ImportError:
        pass
    else:
        if isinstance(array, torch.Tensor):
            return "torch"

    try:
        import jax
    except ImportError:
        pass
    else:
        if isinstance(array, jax.Array):
            return "jax"

    return "dlpack"


def _array_from_dlpack(tensor, backend):
    """Convert a borrowed DLPack tensor from the C API to the requested backend."""
    if backend is None:
        raise ValueError(
            "Arrays backend not initialized, please set System.arrays_backend"
        )

    if backend == "torch":
        import torch

        if torch.__version__ < (2, 9):
            # torch < 2.9 only supports the unversioned DLPack protocol, which can not
            # represent read-only data. More recent versions ignore the read-only flag,
            # so we remove it here to get the same behavior. This only changes the
            # flags of this export, and not the data in the system itself.
            tensor[0].flags &= ~DLPACK_FLAG_BITMASK_READ_ONLY

        return torch.from_dlpack(DLPackArray(tensor))

    wrapped = DLPackArray(tensor)
    if backend == "dlpack":
        return wrapped
    if backend == "numpy":
        return np.from_dlpack(wrapped)
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.from_dlpack(wrapped)

    raise ValueError(f"Unknown arrays backend: {backend}")


def _copy_system_ptr(ptr):
    # ctypes does not always copy pointers: `ptr` can be a view of memory owned by
    # someone else (e.g. the result of indexing a C array, `systems[i]`), which would
    # keep reading the address from that memory, even after it is freed. `ctypes.cast`
    # creates a new pointer object holding a copy of the address.
    return ctypes.cast(ptr, ctypes.POINTER(mta_system_t))


class System:
    """
    An atomistic system used as input to metatomic models.

    This class wraps the ``mta_system_t`` type from the C API. It can either own
    the underlying system (freed when the :py:class:`System` is
    garbage-collected), or be a non-owning view of a system owned elsewhere (for
    example a system passed to a model by the runtime).

    For example, the following creates a system containing a water molecule in a
    non-periodic cell:

    .. code-block:: python

        import numpy as np
        from metatomic import System

        system = System(
            types=np.array([8, 1, 1], dtype=np.int32),
            positions=np.array(
                [
                    [0.000, 0.000, 0.000],
                    [0.757, 0.586, 0.000],
                    [-0.757, 0.586, 0.000],
                ],
                dtype=np.float64,
            ),
            cell=np.zeros((3, 3), dtype=np.float64),
            pbc=np.array([False, False, False]),
            length_unit="angstrom",
        )

    The arrays returned by :py:attr:`System.types`, :py:attr:`System.positions`,
    :py:attr:`System.cell`, and :py:attr:`System.pbc` use the configured arrays
    backend. They keep the underlying data alive even if the original
    :py:class:`System` is deleted. While any of these arrays is still alive,
    :py:meth:`System.add_pairs` and :py:meth:`System.add_custom_data` cannot
    run: drop or delete the borrowed arrays first.

    In a system passed to a model, the arrays (as well as pair lists and custom data)
    can be views of the engine's own buffers, which the engine modifies between calls. A
    model that keeps any of this data after :py:meth:`BaseModel.execute_inner` returns
    must make its own copy.

    .. seealso::

        :py:func:`systems_from` converts ASE, chemfiles and PySCF data to a
        :py:class:`System`.

    Pair lists can be attached to a system using :py:meth:`System.add_pairs`.
    Each pair list is identified by a :py:class:`PairListOptions` object.
    Arbitrary per-system data stored as a :py:class:`metatensor.TensorMap` can
    be attached with :py:meth:`System.add_custom_data`.

    All C API errors are raised as :py:class:`metatomic.MetatomicError`.
    """

    def __init__(
        self,
        types,
        positions,
        cell,
        pbc,
        *,
        length_unit,
        arrays_backend=None,
    ):
        """
        Create a new :py:class:`System` from arrays that export the DLPack
        protocol (NumPy, PyTorch, JAX, ...).

        Ownership of the four arrays is transferred to the new system through
        DLPack. The arrays must already have the dtype and layout expected by
        :c:func:`mta_system_create`. The arrays backend used by the getters is
        guessed from the four arrays unless ``arrays_backend`` is given. When
        omitted, all four arrays must use the same backend.

        :param types: array with shape ``(n_atoms,)`` of atomic types (``int32``)
        :param positions: array with shape ``(n_atoms, 3)`` of atomic positions
        :param cell: array with shape ``(3, 3)`` of unit cell vectors
        :param pbc: array with shape ``(3,)`` of periodic boundary conditions
        :param length_unit: unit of length used by ``positions`` and ``cell``
        :param arrays_backend: arrays backend used by :py:attr:`types`,
            :py:attr:`positions`, :py:attr:`cell`, and :py:attr:`pbc`. One of
            ``"numpy"``, ``"torch"``, ``"jax"``, or ``"dlpack"``. Guessed from
            the four arrays when omitted.
        """
        self._lib = _get_library()
        self._is_view = False
        if arrays_backend is None:
            guessed = {
                "types": _guess_arrays_backend(types),
                "positions": _guess_arrays_backend(positions),
                "cell": _guess_arrays_backend(cell),
                "pbc": _guess_arrays_backend(pbc),
            }
            backends = set(guessed.values())
            if len(backends) > 1:
                details = ", ".join(
                    f"{name}={backend}" for name, backend in guessed.items()
                )
                raise ValueError(
                    "all System arrays must use the same arrays backend when "
                    f"arrays_backend is omitted, got {details}"
                )
            self.arrays_backend = next(iter(backends))
        else:
            self.arrays_backend = arrays_backend

        arrays = {
            mta_system_data_kind.MTA_SYSTEM_DATA_TYPES: types,
            mta_system_data_kind.MTA_SYSTEM_DATA_POSITIONS: positions,
            mta_system_data_kind.MTA_SYSTEM_DATA_CELL: cell,
            mta_system_data_kind.MTA_SYSTEM_DATA_PBC: pbc,
        }

        # keep a reference to the arrays and their backend, to return them from the
        # getters. Torch tensors requiring gradients can not be exported through
        # DLPack, so we give a detached version to the C API.
        self._python_arrays = {}
        for kind, array in arrays.items():
            backend = _guess_arrays_backend(array)
            self._python_arrays[kind] = (backend, array)
            if backend == "torch":
                arrays[kind] = array.detach()

        # `mta_system_create` requires the data to be ready. On CUDA, `__dlpack__`
        # without a stream makes the data ready on the legacy default stream, which
        # is the one used by metatomic to validate the data. DLPack does not define
        # how to synchronize data on Metal, so we wait for torch to finish producing
        # the data instead.
        synchronize_torch_mps(positions)

        ptr = ctypes.POINTER(mta_system_t)()
        self._lib.mta_system_create(
            str(length_unit).encode("utf8"),
            array_as_dlpack(arrays[mta_system_data_kind.MTA_SYSTEM_DATA_TYPES]),
            array_as_dlpack(arrays[mta_system_data_kind.MTA_SYSTEM_DATA_POSITIONS]),
            array_as_dlpack(arrays[mta_system_data_kind.MTA_SYSTEM_DATA_CELL]),
            array_as_dlpack(arrays[mta_system_data_kind.MTA_SYSTEM_DATA_PBC]),
            ctypes.byref(ptr),
        )
        check_pointer(ptr)
        self._ptr = ptr

    def _check_not_view(self, method_name: str):
        if self._is_view:
            raise ValueError(
                f"can not call System.{method_name} on this system since it is "
                "a view of a system owned elsewhere."
            )

    @staticmethod
    def unsafe_from_ptr(system):
        """
        Create an owning :py:class:`System` from a raw ``mta_system_t`` pointer.

        The :py:class:`System` takes ownership of the pointer and will free it
        when garbage-collected. Set :py:attr:`arrays_backend` before accessing
        :py:attr:`types`, :py:attr:`positions`, :py:attr:`cell`, or
        :py:attr:`pbc`.
        """
        check_pointer(system)
        obj = System.__new__(System)
        obj._lib = _get_library()
        obj._ptr = _copy_system_ptr(system)
        obj._is_view = False
        obj._arrays_backend = None
        obj._python_arrays = {}
        return obj

    @staticmethod
    def unsafe_view_from_ptr(system):
        """
        Create a non-owning :py:class:`System` view from a raw ``mta_system_t``
        pointer. The system will *not* be freed when the :py:class:`System` is
        destroyed, and must outlive it. Set :py:attr:`arrays_backend` before
        accessing :py:attr:`types`, :py:attr:`positions`, :py:attr:`cell`, or
        :py:attr:`pbc`.
        """
        check_pointer(system)
        obj = System.__new__(System)
        obj._lib = _get_library()
        obj._ptr = _copy_system_ptr(system)
        obj._is_view = True
        obj._arrays_backend = None
        obj._python_arrays = {}
        return obj

    def as_mta_system_t(self):
        """
        Get the underlying C pointer for this :py:class:`System`.

        This class still manages the system memory after the call. Use
        :py:meth:`System.release` to take ownership of the pointer.
        """
        if not self._ptr:
            raise ValueError("this System has been released and can no longer be used")
        return self._ptr

    def release(self):
        """
        Release the underlying C pointer of this :py:class:`System`.

        This class is no longer managing the system memory after the call.
        """
        self._check_not_view("release")
        ptr = self.as_mta_system_t()
        self._ptr = None
        self._is_view = True
        return ptr

    def __del__(self):
        if (
            getattr(self, "_lib", None) is not None
            and getattr(self, "_ptr", None)
            and not getattr(self, "_is_view", True)
        ):
            self._lib.mta_system_free(self._ptr)

    def __len__(self) -> int:
        """Number of atoms in this system."""
        size = c_uintptr_t()
        self._lib.mta_system_size(self.as_mta_system_t(), ctypes.byref(size))
        return size.value

    @property
    def length_unit(self) -> str:
        """Unit of length used by the positions and cell of this system."""
        unit = mta_string_t()
        self._lib.mta_system_get_length_unit(self.as_mta_system_t(), ctypes.byref(unit))
        return string_from_mta(unit)

    @property
    def arrays_backend(self) -> Optional[str]:
        """
        Arrays backend used by :py:attr:`types`, :py:attr:`positions`,
        :py:attr:`cell`, and :py:attr:`pbc`.

        One of ``"numpy"``, ``"torch"``, ``"jax"``, or ``"dlpack"``, or
        ``None`` if this :py:class:`System` was created from a C pointer and
        :py:attr:`arrays_backend` has not been set yet.
        """
        return self._arrays_backend

    @arrays_backend.setter
    def arrays_backend(self, backend: str):
        if backend not in _ARRAYS_BACKENDS:
            raise ValueError(f"Unknown arrays backend: {backend}")

        if backend == "torch":
            try:
                import torch  # noqa: F401
            except ImportError as err:
                raise ValueError(
                    "arrays backend 'torch' requires the torch package"
                ) from err
        elif backend == "jax":
            try:
                import jax.numpy  # noqa: F401
            except ImportError as err:
                raise ValueError(
                    "arrays backend 'jax' requires the jax package"
                ) from err

        self._arrays_backend = backend

    def _data(self, kind):
        if self._arrays_backend is None:
            raise ValueError(
                "Arrays backend not initialized, please set System.arrays_backend"
            )

        # if the user passed a Python array to the constructor, return it directly
        # instead of going through the C API and DLPack. This keeps autograd tracking
        # for torch tensors.
        if kind in self._python_arrays:
            backend, array = self._python_arrays[kind]
            if backend == self._arrays_backend:
                return array

        tensor = ctypes.POINTER(DLManagedTensorVersioned)()
        self._lib.mta_system_get_data(
            self.as_mta_system_t(), kind, ctypes.byref(tensor)
        )
        check_pointer(tensor)
        return _array_from_dlpack(tensor, self._arrays_backend)

    @property
    def types(self):
        """
        Atomic types of all atoms, as an array with shape ``(n_atoms,)``.

        The returned array uses the configured :py:attr:`arrays_backend`.
        """
        return self._data(mta_system_data_kind.MTA_SYSTEM_DATA_TYPES)

    @property
    def positions(self):
        """
        Positions of all atoms, as an array with shape ``(n_atoms, 3)``.

        The returned array uses the configured :py:attr:`arrays_backend`.
        """
        return self._data(mta_system_data_kind.MTA_SYSTEM_DATA_POSITIONS)

    @property
    def cell(self):
        """
        Unit cell, as an array with shape ``(3, 3)``.

        The returned array uses the configured :py:attr:`arrays_backend`.
        """
        return self._data(mta_system_data_kind.MTA_SYSTEM_DATA_CELL)

    @property
    def pbc(self):
        """
        Periodic boundary conditions, as an array with shape ``(3,)``.

        The returned array uses the configured :py:attr:`arrays_backend`.
        """
        return self._data(mta_system_data_kind.MTA_SYSTEM_DATA_PBC)

    @property
    def device(self):
        """
        Device of all the arrays stored in this :py:class:`System`.

        This is ``"cpu"`` for the ``"numpy"`` arrays backend, the ``device`` of
        :py:attr:`positions` for the ``"torch"`` and ``"jax"`` backends, and a
        :py:class:`ctypes_dlpack.DLDevice` for the ``"dlpack"`` backend.
        """
        if self.arrays_backend == "dlpack":
            tensor = ctypes.POINTER(DLManagedTensorVersioned)()
            self._lib.mta_system_get_data(
                self.as_mta_system_t(),
                mta_system_data_kind.MTA_SYSTEM_DATA_POSITIONS,
                ctypes.byref(tensor),
            )
            check_pointer(tensor)

            # calls the deleter of `tensor` when garbage collected
            wrapped = DLPackArray(tensor)

            device = DLDevice.from_buffer_copy(tensor.contents.dl_tensor.device)
            del wrapped

            return device
        elif self.arrays_backend == "numpy":
            return "cpu"
        else:
            return self.positions.device

    @property
    def dtype(self):
        """
        Data type of the floating point arrays (:py:attr:`positions` and
        :py:attr:`cell`) stored in this :py:class:`System`.

        This is the ``dtype`` of :py:attr:`positions` for the ``"numpy"``,
        ``"torch"`` and ``"jax"`` backends, and a
        :py:class:`ctypes_dlpack.DLDataType` for the ``"dlpack"`` backend.
        """
        if self.arrays_backend == "dlpack":
            tensor = ctypes.POINTER(DLManagedTensorVersioned)()
            self._lib.mta_system_get_data(
                self.as_mta_system_t(),
                mta_system_data_kind.MTA_SYSTEM_DATA_POSITIONS,
                ctypes.byref(tensor),
            )
            check_pointer(tensor)

            # calls the deleter of `tensor` when garbage collected
            wrapped = DLPackArray(tensor)

            dtype = DLDataType.from_buffer_copy(tensor.contents.dl_tensor.dtype)
            del wrapped

            return dtype
        else:
            return self.positions.dtype

    def to(
        self,
        *args,
        dtype=None,
        device=None,
        non_blocking: bool = False,
    ) -> "System":
        """
        Move all the arrays in this system to the given ``dtype`` and ``device``.

        This creates a new :py:class:`System`, including the pair lists and custom
        data. Only systems with an :py:attr:`arrays_backend` of ``"numpy"`` or
        ``"torch"`` can be moved, and numpy arrays can only be on the CPU. The
        ``dtype`` and ``device`` can also be given as positional arguments, in any
        order.

        :param dtype: new dtype to use for all floating point arrays (positions, cell,
            pair lists and custom data). The dtype stays the same if this is set to
            ``None``.
        :param device: new device to use for all arrays. The device stays the same if
            this is set to ``None``.
        :param non_blocking: If this is ``True`` and the system contains ``"torch"``
            arrays, the function tries to move the data asynchronously. See
            :py:meth:`torch.Tensor.to` for more information.
        """
        dtype, device = _to_arguments_parse(args, dtype, device)

        types = self.types
        positions = self.positions
        cell = self.cell
        pbc = self.pbc
        if self.arrays_backend == "numpy":
            if device is not None and str(device) != "cpu":
                raise ValueError(
                    f"can not move a System with numpy arrays to device '{device}'"
                )
            if dtype is not None:
                positions = positions.astype(dtype, copy=False)
                cell = cell.astype(dtype, copy=False)
        elif self.arrays_backend == "torch":
            # change the dtype and device separately: with torch 2.14, doing both
            # in one call when moving from CPU to MPS breaks the gradients
            positions = positions.to(dtype=dtype, non_blocking=non_blocking)
            cell = cell.to(dtype=dtype, non_blocking=non_blocking)

            types = types.to(device=device, non_blocking=non_blocking)
            positions = positions.to(device=device, non_blocking=non_blocking)
            cell = cell.to(device=device, non_blocking=non_blocking)
            pbc = pbc.to(device=device, non_blocking=non_blocking)
        else:
            raise ValueError(
                "System.to requires the arrays backend to be 'numpy' or 'torch', "
                f"got '{self.arrays_backend}'"
            )

        system = System(
            types,
            positions,
            cell,
            pbc,
            length_unit=self.length_unit,
            arrays_backend=self.arrays_backend,
        )

        # the pairs and custom data can contain arrays from any backend (e.g. numpy
        # arrays given to a torch system), convert them to the system backend
        for options in self.known_pairs():
            pairs = self.pairs(options).to(
                dtype=dtype,
                device=device,
                array_backend=self.arrays_backend,
                non_blocking=non_blocking,
            )
            system.add_pairs(options, pairs)

        for name in self.known_custom_data():
            data = self.custom_data(name).to(
                dtype=dtype,
                device=device,
                array_backend=self.arrays_backend,
                non_blocking=non_blocking,
            )
            system.add_custom_data(name, data)

        return system

    def add_pairs(self, options: PairListOptions, pairs: TensorBlock):
        """
        Add a pair list (neighbor list) to this system.

        Ownership of ``pairs`` is transferred to this :py:class:`System`, the
        pairs can no longer be used after this function.

        This function should be called first, before anyone tries to access
        :py:attr:`types`, :py:attr:`positions`, :py:attr:`cell`, or
        :py:attr:`pbc`.

        :param options: :py:class:`PairListOptions` describing the pair list
        :param pairs: pair data, stored as a metatensor block
        """
        if not isinstance(options, PairListOptions):
            raise TypeError(f"`options` must be a PairListOptions, not {type(options)}")
        if not isinstance(pairs, TensorBlock):
            raise TypeError(
                f"`pairs` must be a metatensor TensorBlock, not {type(pairs)}"
            )

        # As for the system creation, `mta_system_add_pairs` requires the data to be
        # ready.
        synchronize_torch_mps(pairs.values)

        self._lib.mta_system_add_pairs(
            self.as_mta_system_t(),
            json.dumps(options.to_dict()).encode("utf8"),
            pairs.release(),
        )

    def pairs(self, options: PairListOptions) -> TensorBlock:
        """Get a previously stored pair list matching ``options``."""
        if not isinstance(options, PairListOptions):
            raise TypeError(f"`options` must be a PairListOptions, not {type(options)}")
        block = ctypes.POINTER(mts_block_t)()
        self._lib.mta_system_get_pairs(
            self.as_mta_system_t(),
            json.dumps(options.to_dict()).encode("utf8"),
            ctypes.byref(block),
        )
        check_pointer(block)

        # metatensor does not support "dlpack" as an array backend
        mts_array_backend = self._arrays_backend
        if self._arrays_backend == "dlpack":
            mts_array_backend = None

        return TensorBlock.unsafe_view_from_ptr(
            block,
            parent=self,
            array_backend=mts_array_backend,
        )

    def known_pairs(self) -> list[PairListOptions]:
        """Options of all pair lists registered with this system."""
        options = mta_string_t()
        self._lib.mta_system_known_pairs(self.as_mta_system_t(), ctypes.byref(options))
        data = json.loads(string_from_mta(options))
        return [PairListOptions.from_dict(item) for item in data]

    def add_custom_data(self, name: str, data: TensorMap):
        """
        Add custom data to this system, stored under ``name``.

        Ownership of ``data`` is transferred to this :py:class:`System`, the
        data can no longer be used after this function.

        This function should be called first, before anyone tries to access
        :py:attr:`types`, :py:attr:`positions`, :py:attr:`cell`, or
        :py:attr:`pbc`.
        """
        if not isinstance(data, TensorMap):
            raise TypeError(f"`data` must be a metatensor TensorMap, not {type(data)}")
        self._lib.mta_system_add_custom_data(
            self.as_mta_system_t(), str(name).encode("utf8"), data.release()
        )

    def custom_data(self, name: str) -> TensorMap:
        """Get the custom data previously stored under ``name``."""
        data = ctypes.POINTER(mts_tensormap_t)()
        self._lib.mta_system_get_custom_data(
            self.as_mta_system_t(), str(name).encode("utf8"), ctypes.byref(data)
        )
        check_pointer(data)

        # metatensor does not support "dlpack" as an array backend
        mts_array_backend = self._arrays_backend
        if self._arrays_backend == "dlpack":
            mts_array_backend = None

        return TensorMap.unsafe_view_from_ptr(
            data,
            parent=self,
            array_backend=mts_array_backend,
        )

    def known_custom_data(self) -> list[str]:
        """Names of all custom data registered with this system."""
        names = mta_string_t()
        self._lib.mta_system_known_custom_data(
            self.as_mta_system_t(), ctypes.byref(names)
        )
        return list(json.loads(string_from_mta(names)))

    def __repr__(self) -> str:
        if not getattr(self, "_ptr", None):
            return "System(<released>)"

        return f"System({len(self)} atoms, length_unit={self.length_unit!r})"
