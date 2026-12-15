import pytest
import torch
import vesin
from metatensor_torch import Labels, TensorBlock

from metatomic_torch import PairListOptions, System, register_autograd_neighbors

from ._tests_utils import torchscript_warning


ALL_DEVICES = ["cpu"]
if torch.cuda.is_available():
    ALL_DEVICES.append("cuda")


def test_pair_list_options():
    options = PairListOptions(3.4, True, True, requested_by=["hello"])

    assert options.cutoff == 3.4
    assert options.full_list
    assert options.strict
    assert options.requested_by == ["hello"]

    options.add_request("another one")
    assert options.requested_by == ["hello", "another one"]

    # No empty requests, no duplicated requests
    options.add_request("")
    options.add_request("hello")
    assert options.requested_by == ["hello", "another one"]

    # the returned list is a copy
    options.requested_by.append("nope")
    assert options.requested_by == ["hello", "another one"]

    assert PairListOptions(3.4, True, True, requested_by=["a"]) == PairListOptions(
        3.4, True, True, requested_by=["b"]
    )
    assert PairListOptions(3.4, True, True) != PairListOptions(3.4, False, True)
    assert PairListOptions(3.4, False, True) != PairListOptions(3.4, False, False)
    assert PairListOptions(3.4, True, True) != PairListOptions(3.5, True, True)

    expected = "PairListOptions(cutoff=3.400000, full_list=True, strict=True)"
    assert str(options) == expected

    expected = """PairListOptions
    cutoff: 3.400000
    full_list: True
    strict: True
    requested by:
        - hello
        - another one
"""

    assert repr(options) == expected


def test_pair_list_options_deprecated(capfd):
    # make sure the warning is emitted every time, since these functions are
    # otherwise only deprecated once per process
    torch.set_warn_always(True)
    try:
        message = (
            "the `requestor` argument of `PairListOptions` is deprecated and will "
            "be removed in a future version, use `requested_by` instead"
        )
        # warnings from the constructor are printed instead of being translated to
        # Python warnings
        with torchscript_warning(capfd, match=message, printed=True):
            options = PairListOptions(3.4, True, True, "hello")
        assert options.requested_by == ["hello"]

        with torchscript_warning(capfd, match=message, printed=True):
            options = PairListOptions(
                3.4, True, True, requestor="hello", requested_by=["first"]
            )
        assert options.requested_by == ["first", "hello"]

        message = (
            "`PairListOptions.add_requestor\\(\\)` is deprecated and will be removed "
            "in a future version, use `PairListOptions.add_request\\(\\)` instead"
        )
        with pytest.warns(DeprecationWarning, match=message):
            options.add_requestor("another one")

        message = (
            "`PairListOptions.requestors\\(\\)` is deprecated and will be removed "
            "in a future version, use `PairListOptions.requested_by` instead"
        )
        with pytest.warns(DeprecationWarning, match=message):
            assert options.requestors() == ["first", "hello", "another one"]
    finally:
        torch.set_warn_always(False)


def compute_neighbors_with_vesin(system, options):
    # options.strict is ignored by this function, since vesin only computes strict NL,
    # and these are valid even with `strict=False`

    device = system.positions.device

    # vesin runs on the same device as the input tensors (including CUDA), and
    # returns torch tensors on this device
    calculator = vesin.NeighborList(
        cutoff=options.engine_cutoff(engine_length_unit="angstrom"),
        full_list=options.full_list,
    )
    nl_P, nl_S, nl_D = calculator.compute(
        points=system.positions.detach(),
        box=system.cell.detach(),
        periodic=system.pbc,
        quantities="PSD",
    )

    return TensorBlock(
        values=nl_D.reshape(-1, 3, 1),
        samples=Labels(
            names=[
                "first_atom",
                "second_atom",
                "cell_shift_a",
                "cell_shift_b",
                "cell_shift_c",
            ],
            # pairs are returned as uint64, which can not be promoted with int32
            values=torch.hstack([nl_P.to(torch.int32), nl_S]),
            assume_unique=True,
        ),
        components=[Labels.range("xyz", 3).to(device)],
        properties=Labels.range("distance", 1).to(device),
    )


def synthetic_neighbors(system):
    # A few pairs with distance vectors matching the system positions and cell. This
    # is not a complete neighbor list, but it is enough for the consistency checks in
    # `register_autograd_neighbors`.
    device = system.positions.device

    pairs = torch.tensor(
        [[0, 1, 0, 0, 0], [0, 2, 1, 0, 0], [1, 2, 0, -1, 1], [2, 2, 0, 0, 1]],
        device=device,
    )
    positions = system.positions.detach()
    shifts = pairs[:, 2:].to(positions.dtype) @ system.cell.detach()
    distances = positions[pairs[:, 1]] - positions[pairs[:, 0]] + shifts

    return TensorBlock(
        values=distances.reshape(-1, 3, 1),
        samples=Labels(
            names=[
                "first_atom",
                "second_atom",
                "cell_shift_a",
                "cell_shift_b",
                "cell_shift_c",
            ],
            values=pairs.to(torch.int32),
        ),
        components=[Labels.range("xyz", 3).to(device)],
        properties=Labels.range("distance", 1).to(device),
    )


@pytest.mark.parametrize("device", ALL_DEVICES)
def test_neighbors_autograd(device):
    torch.manual_seed(0xDEADBEEF)
    n_atoms = 20
    approx_cell_size = 6.0
    positions = approx_cell_size * torch.rand(
        n_atoms, 3, dtype=torch.float64, requires_grad=True, device=device
    )
    cell = approx_cell_size * (
        torch.eye(3, dtype=torch.float64, device=device)
        + 0.1 * torch.rand(3, 3, dtype=torch.float64, device=device)
    )
    cell.requires_grad = True

    def compute(positions, cell, options):
        system = System(
            torch.tensor([6] * len(positions), device=positions.device),
            positions,
            cell,
            pbc=torch.tensor([True, True, True], device=positions.device),
            length_unit="angstrom",
        )
        neighbors = compute_neighbors_with_vesin(system, options)
        register_autograd_neighbors(system, neighbors, check_consistency=True)
        return neighbors.values.sum()

    options = PairListOptions(cutoff=2.0, full_list=False, strict=True)
    torch.autograd.gradcheck(
        compute,
        (positions, cell, options),
        fast_mode=True,
    )

    options = PairListOptions(cutoff=2.0, full_list=True, strict=True)
    torch.autograd.gradcheck(
        compute,
        (positions, cell, options),
        fast_mode=True,
    )


def test_neighbor_autograd_errors():
    n_atoms = 20
    cell_size = 6.0
    positions = cell_size * torch.rand(
        n_atoms, 3, dtype=torch.float64, requires_grad=True
    )
    cell = cell_size * torch.eye(3, dtype=torch.float64, requires_grad=True)

    system = System(
        torch.tensor([6] * len(positions)),
        positions,
        cell,
        pbc=torch.tensor([True, True, True]),
        length_unit="angstrom",
    )
    neighbors = synthetic_neighbors(system)
    register_autograd_neighbors(system, neighbors, check_consistency=True)

    system = System(
        torch.tensor([6] * len(positions)),
        positions,
        cell,
        pbc=torch.tensor([True, True, True]),
        length_unit="angstrom",
    )
    message = (
        "`neighbors` is already part of a computational graph, "
        "detach it before calling `register_autograd_neighbors\\(\\)`"
    )
    with pytest.raises(ValueError, match=message):
        register_autograd_neighbors(system, neighbors)

    message = (
        r"one neighbor pair does not match its metadata: the pair between atom \d+ and "
        r"atom \d+ for the \[.*?\] cell shift should have a distance vector "
        r"of \[.*?\] but has a distance vector of \[.*?\]"
    )

    system = System(
        torch.tensor([6] * len(positions)),
        positions,
        cell,
        pbc=torch.tensor([True, True, True]),
        length_unit="angstrom",
    )
    neighbors = synthetic_neighbors(system)
    neighbors.values[:] *= 3
    with pytest.raises(ValueError, match=message):
        register_autograd_neighbors(system, neighbors, check_consistency=True)
    neighbors.values[:] /= 3

    system = System(
        torch.tensor([6] * len(positions)),
        positions,
        cell,
        pbc=torch.tensor([True, True, True]),
        length_unit="angstrom",
    )
    neighbors = neighbors.to(torch.float32)
    message = (
        "`system` and `neighbors` must have the same dtype, "
        "got torch.float64 and torch.float32"
    )
    with pytest.raises(ValueError, match=message):
        register_autograd_neighbors(system, neighbors, check_consistency=True)

    message = (
        r"`system` and `neighbors` must be on the same device, got meta and [\w:]+"
    )
    system = System(
        torch.tensor([6] * len(positions), device="meta"),
        positions.to(torch.device("meta")),
        cell.to(torch.device("meta")),
        pbc=torch.tensor([True, True, True]).to(torch.device("meta")),
        length_unit="angstrom",
    )
    with pytest.raises(ValueError, match=message):
        register_autograd_neighbors(system, neighbors, check_consistency=True)


def test_torch_script():
    # make sure functions that have side effects are properly included in the
    # TorchScript code

    @torch.jit.script
    def test_function(system: System, neighbors: TensorBlock, check_consistency: bool):
        register_autograd_neighbors(system, neighbors, check_consistency)

    assert "ops.metatomic.register_autograd_neighbors" in test_function.code
