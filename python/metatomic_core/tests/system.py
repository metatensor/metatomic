import copy
import math
import operator
import sys

import numpy as np
import pytest
from ctypes_dlpack import (
    DLDataType,
    DLDataTypeCode,
    DLDevice,
    DLDeviceType,
    DLPackArray,
)
from metatensor import Labels, TensorBlock, TensorMap

from metatomic import MetatomicError, PairListOptions, System

from ._tests_utils import can_use_mps_backend


### ================================================================================ ###
###                                  PairListOptions                                 ###
### ================================================================================ ###


@pytest.fixture
def pair_options():
    return PairListOptions(
        cutoff=3.5,
        full_list=True,
        strict=False,
        requested_by=["nl-1", "nl-2"],
    )


def test_pair_options(pair_options):
    assert pair_options.strict is False
    assert pair_options.requested_by == ["nl-1", "nl-2"]

    # setters & getters
    pair_options.cutoff = 1.0
    pair_options.full_list = False
    pair_options.strict = True
    assert pair_options.cutoff == 1.0
    assert pair_options.full_list is False
    assert pair_options.strict is True

    defaults = PairListOptions(cutoff=3.5, full_list=True)
    assert defaults.cutoff == 3.5
    assert defaults.full_list is True
    # `strict` defaults to True
    assert defaults.strict is True
    assert defaults.requested_by == []


def test_pair_options_invalid_cutoff():
    for cutoff in [0.0, -1.0, math.inf, -math.inf, math.nan]:
        message = "cutoff must be a finite positive number"
        with pytest.raises(ValueError, match=message):
            PairListOptions(cutoff=cutoff, full_list=True)


def test_pair_options_requested_by(pair_options):
    options = PairListOptions(cutoff=3.5, full_list=True)

    options.add_request("nl-1")
    options.add_request("nl-2")
    # empty strings and duplicates are ignored, first-seen order is preserved
    options.add_request("nl-1")
    options.add_request("")
    assert options.requested_by == ["nl-1", "nl-2"]

    # the returned list is a copy
    options.requested_by.append("nl-3")
    assert options.requested_by == ["nl-1", "nl-2"]

    # the property is read-only
    message = "property 'requested_by' of 'PairListOptions' object has no setter"
    with pytest.raises(AttributeError, match=message):
        options.requested_by = ["a"]

    options = PairListOptions(
        cutoff=3.5, full_list=True, requested_by=["a", "", "b", "a"]
    )
    assert options.requested_by == ["a", "b"]

    # a bare string is a Sequence[str] but would silently split into characters
    message = "requested_by must be a sequence of strings, not a single string"
    with pytest.raises(TypeError, match=message):
        PairListOptions(cutoff=3.5, full_list=True, requested_by="engine")

    options = PairListOptions(cutoff=3.5, full_list=True, requested_by=("a", "b"))
    assert options.requested_by == ["a", "b"]

    # handle duplicate/empty strings in from_dict
    data = pair_options.to_dict()
    data["requested_by"] = ["a", "", "b", "a"]

    parsed = PairListOptions.from_dict(data)
    assert parsed.requested_by == ["a", "b"]


def test_pair_options_comparison(pair_options):
    # `requested_by` is ignored when comparing
    other = copy.deepcopy(pair_options)
    other.add_request("nl-3")
    assert pair_options == other
    assert hash(pair_options) == hash(other)

    other = copy.deepcopy(pair_options)
    other.cutoff = 4.0
    assert pair_options != other
    assert pair_options < other
    assert pair_options <= other
    assert other > pair_options
    assert other >= pair_options

    other = copy.deepcopy(pair_options)
    other.strict = True
    assert pair_options != other
    assert pair_options < other

    # a pair list compares equal to (and neither before nor after) itself
    same = copy.deepcopy(pair_options)
    assert pair_options <= same
    assert pair_options >= same
    assert not pair_options < same
    assert not pair_options > same

    assert pair_options != "not a PairListOptions"
    for op, symbol in [
        (operator.lt, "<"),
        (operator.le, "<="),
        (operator.gt, ">"),
        (operator.ge, ">="),
    ]:
        message = (
            f"'{symbol}' not supported between instances of 'PairListOptions' and 'str'"
        )
        with pytest.raises(TypeError, match=message):
            op(pair_options, "not a PairListOptions")

    unsorted = [
        PairListOptions(cutoff=4.0, full_list=False),
        PairListOptions(cutoff=1.0, full_list=True),
        PairListOptions(cutoff=1.0, full_list=False),
    ]
    assert sorted(unsorted) == [unsorted[2], unsorted[1], unsorted[0]]


def test_pair_options_roundtrip(pair_options):
    data = pair_options.to_dict()

    assert data == {
        "type": "metatomic_pair_list_options",
        "cutoff": "0x400c000000000000",
        "full_list": True,
        "strict": False,
        "requested_by": ["nl-1", "nl-2"],
    }

    parsed = PairListOptions.from_dict(data)
    assert parsed == pair_options
    assert parsed.requested_by == pair_options.requested_by


def test_pair_options_cutoff_keeps_full_precision():
    options = PairListOptions(cutoff=1.0 / 3.0, full_list=True)
    parsed = PairListOptions.from_dict(options.to_dict())
    assert parsed.cutoff == options.cutoff


def test_pair_options_from_dict_errors(pair_options):
    def corrupted(**kwargs):
        data = pair_options.to_dict()
        data.update(kwargs)
        return data

    def without(key):
        data = pair_options.to_dict()
        del data[key]
        return data

    # each case corrupts exactly one field of an otherwise valid object
    cases = [
        (
            "not an object",
            "invalid JSON data for PairListOptions, expected an object",
        ),
        (
            corrupted(type="something-else"),
            "'type' in JSON for PairListOptions must be 'metatomic_pair_list_options'",
        ),
        (
            without("cutoff"),
            "'cutoff' in JSON for PairListOptions must be a hex-encoded string, "
            "got 'None'",
        ),
        (
            corrupted(cutoff="not-hex"),
            "'cutoff' in JSON for PairListOptions must be a hex-encoded string, "
            "got 'not-hex'",
        ),
        (
            corrupted(cutoff=3.5),
            "'cutoff' in JSON for PairListOptions must be a hex-encoded string, "
            "got '3.5'",
        ),
        (
            corrupted(cutoff="0x7ff8000000000000"),  # NaN
            "'cutoff' in JSON for PairListOptions must be a finite positive number",
        ),
        (
            corrupted(cutoff="0x7ff0000000000000"),  # +inf
            "'cutoff' in JSON for PairListOptions must be a finite positive number",
        ),
        (
            corrupted(cutoff="0xbff0000000000000"),  # -1.0
            "'cutoff' in JSON for PairListOptions must be a finite positive number",
        ),
        (
            corrupted(cutoff="0x0"),  # 0.0
            "'cutoff' in JSON for PairListOptions must be a finite positive number",
        ),
        (
            corrupted(full_list="yes"),
            "'full_list' in JSON for PairListOptions must be a boolean",
        ),
        (
            without("strict"),
            "'strict' in JSON for PairListOptions must be a boolean",
        ),
        (
            corrupted(requested_by="nl-1"),
            "'requested_by' in JSON for PairListOptions must be an array",
        ),
        (
            corrupted(requested_by=["nl-1", 42]),
            "'requested_by' in JSON for PairListOptions must be an array of strings",
        ),
    ]

    for data, message in cases:
        with pytest.raises(ValueError, match=message):
            PairListOptions.from_dict(data)


### ================================================================================ ###
###                                      System                                      ###
### ================================================================================ ###


@pytest.fixture
def system():
    n_atoms = 4
    types = np.array([i * 3 + 1 for i in range(n_atoms)], dtype=np.int32)
    positions = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        positions[i] = (i * 3 + 1, i * 3 + 2, i * 3 + 3)
    cell = np.array(
        [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=np.float64,
    )
    pbc = np.array([True, False, True])
    return System(types, positions, cell, pbc, length_unit="nm")


@pytest.fixture
def pair_block():
    return TensorBlock(
        values=np.array([[[1.5], [2.5], [3.5]]], dtype=np.float64),
        samples=Labels(
            [
                "first_atom",
                "second_atom",
                "cell_shift_a",
                "cell_shift_b",
                "cell_shift_c",
            ],
            np.array([[0, 1, 0, 0, 0]], dtype=np.int32),
        ),
        components=[Labels("xyz", np.array([[0], [1], [2]], dtype=np.int32))],
        properties=Labels("distance", np.array([[0]], dtype=np.int32)),
    )


@pytest.fixture
def custom_data():
    block = TensorBlock(
        values=np.array([[42.0]], dtype=np.float64),
        samples=Labels("sample", np.array([[0]], dtype=np.int32)),
        components=[],
        properties=Labels("property", np.array([[0]], dtype=np.int32)),
    )
    return TensorMap(Labels("key", np.array([[0]], dtype=np.int32)), [block])


def test_system_basics(system):
    assert system.size == 4
    assert len(system) == 4
    assert system.length_unit == "nm"
    assert system.arrays_backend == "numpy"
    assert isinstance(system.positions, np.ndarray)


def test_system_construction_errors():
    types = np.array([1, 2, 3], dtype=np.float32)
    positions = np.zeros((3, 3), dtype=np.float32)
    cell = np.eye(3, dtype=np.float32)
    pbc = np.array([True, True, True])
    message = "invalid parameter: `types` must be a tensor of 32-bit integers"
    with pytest.raises(MetatomicError, match=message):
        System(types, positions, cell, pbc, length_unit="Angstrom")


def test_system_data():
    # Not a fixture: `del system` below has to drop the only reference.
    n_atoms = 4
    types_in = np.array([i * 3 + 1 for i in range(n_atoms)], dtype=np.int32)
    positions_in = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        positions_in[i] = (i * 3 + 1, i * 3 + 2, i * 3 + 3)
    cell_in = np.array(
        [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=np.float64,
    )
    pbc_in = np.array([True, False, True])
    system = System(types_in, positions_in, cell_in, pbc_in, length_unit="nm")

    # systems created from Python return the arrays given to the constructor
    assert system.types is types_in
    assert system.positions is positions_in
    assert system.cell is cell_in
    assert system.pbc is pbc_in

    # views of the same system borrow the arrays from the C API
    view = System.unsafe_view_from_ptr(system.as_mta_system_t())
    view.arrays_backend = "numpy"

    types = np.asarray(view.types)
    assert types.shape == (4,)
    assert not types.flags.writeable
    assert types[0] == 1
    assert types[3] == 10

    positions = np.asarray(view.positions)
    assert positions.shape == (4, 3)
    assert not positions.flags.writeable
    assert positions[0, 0] == 1.0
    assert positions[3, 0] == 10.0

    cell = np.asarray(view.cell)
    assert cell.shape == (3, 3)
    assert not cell.flags.writeable

    pbc = np.asarray(view.pbc)
    assert pbc.shape == (3,)
    assert not pbc.flags.writeable
    assert bool(pbc[0]) is True
    assert bool(pbc[1]) is False
    assert bool(pbc[2]) is True

    # One reference in this function, and one passed to sys.getrefcount.
    # Python 3.14 avoids that temporary reference.
    if sys.version_info >= (3, 14):
        assert sys.getrefcount(system) == 1
    else:
        assert sys.getrefcount(system) == 2

    # DLPack views keep the backing system storage alive.
    del view
    del system
    assert positions[3, 0] == 10.0


def test_system_pairs(system, pair_block):
    options = PairListOptions(
        cutoff=1.0, full_list=True, strict=False, requested_by=["test"]
    )
    other = PairListOptions(cutoff=22.3, full_list=False)
    other_block = pair_block.copy()
    system.add_pairs(options, pair_block)
    assert repr(pair_block) == "TensorBlock(<empty>)"

    system.add_pairs(other, other_block)

    pairs = system.pairs(options)
    assert len(pairs.samples) == 1
    assert len(pairs.properties) == 1

    known = system.known_pairs()
    assert len(known) == 2
    assert known[0].cutoff == 1.0
    assert known[0].full_list is True
    assert known[0].strict is False
    assert known[0].requested_by == ["test"]

    missing = PairListOptions(cutoff=9.0, full_list=False)
    message = "invalid parameter: no pair list found for the given options"
    with pytest.raises(MetatomicError, match=message):
        system.pairs(missing)


def test_system_custom_data(system, custom_data):
    system.add_custom_data("test::my_data", custom_data.copy())

    data = system.custom_data("test::my_data")
    assert len(data.keys) == 1

    message = (
        "invalid parameter: no custom data for 'test::no_such_data' "
        "found in this system"
    )
    with pytest.raises(MetatomicError, match=message):
        system.custom_data("test::no_such_data")

    system.add_custom_data("test::other_data", custom_data.copy())
    names = sorted(system.known_custom_data())
    assert names == ["test::my_data", "test::other_data"]


def test_system_ownership(system):
    raw = system.as_mta_system_t()

    view = System.unsafe_view_from_ptr(raw)
    assert view.size == 4
    assert view.arrays_backend is None

    message = (
        "can not call System.release on this system since it is "
        "a view of a system owned elsewhere."
    )
    with pytest.raises(ValueError, match=message):
        view.release()

    del view
    assert system.size == 4

    raw = system.release()
    owned = System.unsafe_from_ptr(raw)
    assert owned.size == 4
    assert owned.arrays_backend is None

    message = "this System has been released and can no longer be used"
    with pytest.raises(ValueError, match=message):
        system.size
    assert repr(system) == "System(<released>)"


def test_system_arrays_backend(system):
    raw = system.as_mta_system_t()
    view = System.unsafe_view_from_ptr(raw)

    message = "Arrays backend not initialized, please set System.arrays_backend"
    with pytest.raises(ValueError, match=message):
        view.positions

    view.arrays_backend = "numpy"
    assert view.arrays_backend == "numpy"
    assert isinstance(view.positions, np.ndarray)
    assert view.positions[3, 0] == 10.0
    assert view.device == "cpu"
    assert view.dtype == np.float64

    message = "Unknown arrays backend: nope"
    with pytest.raises(ValueError, match=message):
        system.arrays_backend = "nope"

    system.arrays_backend = "dlpack"
    assert system.arrays_backend == "dlpack"
    assert isinstance(system.positions, DLPackArray)

    device = system.device
    assert isinstance(device, DLDevice)
    assert device.device_type == DLDeviceType.kDLCPU
    assert device.device_id == 0

    dtype = system.dtype
    assert isinstance(dtype, DLDataType)
    assert dtype.code == DLDataTypeCode.kDLFloat
    assert dtype.bits == 64
    assert dtype.lanes == 1


def test_system_arrays_backend_torch():
    torch = pytest.importorskip("torch")

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        types = torch.tensor([1, 4, 7, 10], dtype=torch.int32, device=device)
        positions = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
                [10.0, 11.0, 12.0],
            ],
            dtype=torch.float64,
            device=device,
        )
        cell = torch.tensor(
            [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
            dtype=torch.float64,
            device=device,
        )
        pbc = torch.tensor([True, False, True], device=device)

        system = System(types, positions, cell, pbc, length_unit="nm")
        assert system.arrays_backend == "torch"
        assert isinstance(system.types, torch.Tensor)
        assert isinstance(system.positions, torch.Tensor)
        assert isinstance(system.cell, torch.Tensor)
        assert isinstance(system.pbc, torch.Tensor)
        assert system.positions.device.type == device.type
        assert system.positions[3, 0] == 10.0

        # a view does not keep the python arrays, so it reads through C API
        view = System.unsafe_view_from_ptr(system.as_mta_system_t())
        view.arrays_backend = "torch"
        assert view.positions.device.type == device.type
        assert view.positions[3, 0] == 10.0

        if device.type == "cpu":
            system.arrays_backend = "numpy"
            assert system.arrays_backend == "numpy"
            assert isinstance(system.types, np.ndarray)
            assert isinstance(system.positions, np.ndarray)
            assert isinstance(system.cell, np.ndarray)
            assert isinstance(system.pbc, np.ndarray)
            assert system.positions[3, 0] == 10.0


def test_system_torch_autograd():
    torch = pytest.importorskip("torch")

    types = torch.tensor([1, 4], dtype=torch.int32)
    positions = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=torch.float64)
    positions.requires_grad_(True)
    strain = torch.eye(3, dtype=torch.float64, requires_grad=True)
    cell = torch.eye(3, dtype=torch.float64) @ strain
    pbc = torch.tensor([True, True, True])

    system = System(types, positions, cell, pbc, length_unit="nm")

    # the getters return the tensors given to the constructor, with their graph
    assert system.positions is positions
    assert system.cell is cell
    assert system.types is types
    assert system.pbc is pbc

    system.cell.sum().backward()
    assert torch.all(strain.grad == torch.ones((3, 3)))

    # the data from the C API is the same, without the graph
    system.arrays_backend = "numpy"
    np.testing.assert_equal(system.positions, positions.detach().numpy())

    system.arrays_backend = "torch"
    assert system.positions is positions


def test_system_to(system, pair_block, custom_data):
    system.add_pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True), pair_block
    )
    system.add_custom_data("test::custom", custom_data)

    moved = system.to(np.float32)
    assert moved is not system
    assert moved.length_unit == "nm"
    assert moved.arrays_backend == "numpy"
    assert moved.types.dtype == np.int32
    assert moved.positions.dtype == np.float32
    assert moved.cell.dtype == np.float32
    assert moved.pbc.dtype == np.bool_
    np.testing.assert_equal(moved.positions, system.positions.astype(np.float32))
    np.testing.assert_equal(moved.cell, system.cell.astype(np.float32))

    (options,) = moved.known_pairs()
    assert options == PairListOptions(cutoff=3.5, full_list=True, strict=True)
    pairs = moved.pairs(options)
    assert pairs.values.dtype == np.float32
    np.testing.assert_equal(pairs.values, [[[1.5], [2.5], [3.5]]])
    assert pairs.samples == system.pairs(options).samples

    assert moved.known_custom_data() == ["test::custom"]
    data = moved.custom_data("test::custom")
    assert data.block().values.dtype == np.float32
    np.testing.assert_equal(data.block().values, [[42.0]])

    # the original system is not modified
    assert system.positions.dtype == np.float64
    assert system.pairs(options).values.dtype == np.float64

    # dtype and device can be given in any order, as keywords or positional
    assert system.to("cpu", np.float32).positions.dtype == np.float32
    assert system.to(device="cpu", dtype=np.float32).positions.dtype == np.float32
    assert system.to().positions.dtype == np.float64

    message = "can not move a System with numpy arrays to device 'cuda'"
    with pytest.raises(ValueError, match=message):
        system.to("cuda")

    message = "can not give a dtype twice in System.to"
    with pytest.raises(ValueError, match=message):
        system.to(np.float32, dtype=np.float64)

    message = "can not give a device twice in System.to"
    with pytest.raises(ValueError, match=message):
        system.to("cpu", "cpu")

    message = "System.to takes at most 2 positional arguments, got 3"
    with pytest.raises(ValueError, match=message):
        system.to("cpu", np.float32, np.float32)

    message = "unexpected type in System.to: <class 'list'>"
    with pytest.raises(TypeError, match=message):
        system.to([])

    system.arrays_backend = "dlpack"
    message = (
        "System.to requires the arrays backend to be 'numpy' or 'torch', got 'dlpack'"
    )
    with pytest.raises(ValueError, match=message):
        system.to(np.float32)


def test_system_to_torch(pair_block, custom_data):
    torch = pytest.importorskip("torch")

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    if can_use_mps_backend():
        devices.append(torch.device("mps"))

    for device in devices:
        types = torch.tensor([1, 4], dtype=torch.int32)
        positions = torch.tensor(
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=torch.float64, requires_grad=True
        )
        cell = 2.0 * torch.eye(3, dtype=torch.float64)
        pbc = torch.tensor([True, True, True])
        system = System(types, positions, cell, pbc, length_unit="nm")

        options = PairListOptions(cutoff=3.5, full_list=True, strict=True)
        # numpy pairs and custom data are converted to torch by System.to
        system.add_pairs(options, pair_block.copy())
        system.add_custom_data("test::custom", custom_data.copy())

        # MPS does not support float64
        moved = system.to(device=device, dtype=torch.float32)
        assert moved.arrays_backend == "torch"
        assert moved.device.type == device.type
        assert moved.dtype == torch.float32
        assert moved.types.device.type == device.type
        assert moved.types.dtype == torch.int32
        assert moved.positions.device.type == device.type
        assert moved.positions.dtype == torch.float32
        assert moved.cell.device.type == device.type
        assert moved.cell.dtype == torch.float32
        assert moved.pbc.device.type == device.type
        assert moved.pbc.dtype == torch.bool

        # the new positions are still part of the computational graph
        moved.positions.sum().backward()
        assert torch.all(positions.grad == torch.ones_like(positions))

        pairs = moved.pairs(options)
        assert pairs.values.device.type == device.type
        assert pairs.values.dtype == torch.float32
        assert pairs.samples.device.type == device.type
        torch.testing.assert_close(
            pairs.values.cpu(), torch.tensor([[[1.5], [2.5], [3.5]]])
        )

        data = moved.custom_data("test::custom").block()
        assert data.values.device.type == device.type
        assert data.values.dtype == torch.float32
        torch.testing.assert_close(data.values.cpu(), torch.tensor([[42.0]]))

        # positional arguments, in any order
        moved = system.to(torch.float32, device)
        assert moved.positions.device.type == device.type
        assert moved.positions.dtype == torch.float32


def test_system_arrays_backend_set_torch(system):
    torch = pytest.importorskip("torch")

    system.arrays_backend = "torch"
    assert system.arrays_backend == "torch"
    assert isinstance(system.positions, torch.Tensor)
    assert system.positions[3, 0] == 10.0
    assert system.device == torch.device("cpu")
    assert system.dtype == torch.float64


def test_system_mixed_arrays_backend_requires_explicit():
    torch = pytest.importorskip("torch")

    types = np.array([1, 4, 7, 10], dtype=np.int32)
    positions = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ],
        dtype=torch.float64,
    )
    cell = torch.tensor(
        [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=torch.float64,
    )
    pbc = torch.tensor([True, False, True])

    message = (
        "all System arrays must use the same arrays backend when "
        "arrays_backend is omitted, got types=numpy, positions=torch, "
        "cell=torch, pbc=torch"
    )
    with pytest.raises(ValueError, match=message):
        System(types, positions, cell, pbc, length_unit="nm")

    system = System(
        types, positions, cell, pbc, length_unit="nm", arrays_backend="torch"
    )
    assert system.arrays_backend == "torch"
    assert isinstance(system.positions, torch.Tensor)
    assert system.positions[3, 0] == 10.0


def test_system_arrays_backend_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy

    types = jnp.array([1, 4, 7, 10], dtype=jnp.int32)
    positions = jnp.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ],
        dtype=jnp.float64,
    )
    cell = jnp.array(
        [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=jnp.float64,
    )
    pbc = jnp.array([True, False, True])

    system = System(types, positions, cell, pbc, length_unit="nm")
    assert system.arrays_backend == "jax"
    assert isinstance(system.positions, jax.Array)
    assert float(system.positions[3, 0]) == 10.0
    assert system.device == system.positions.device
    assert system.dtype == jnp.float64


def test_system_arrays_backend_set_jax(system):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    system.arrays_backend = "jax"
    assert system.arrays_backend == "jax"
    assert isinstance(system.positions, jax.Array)
    assert float(system.positions[3, 0]) == 10.0
