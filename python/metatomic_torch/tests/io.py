import io
import os
import pickle

import metatensor_torch
import pytest
import torch
from metatensor_torch import Labels, TensorBlock, TensorMap

import metatomic_torch
from metatomic_torch import PairListOptions, System


@pytest.fixture
def system():
    system = System(
        types=torch.tensor([1, 2, 3, 4]),
        positions=torch.rand((4, 3), dtype=torch.float64),
        cell=torch.rand((3, 3), dtype=torch.float64),
        pbc=torch.tensor([True, True, True], dtype=torch.bool),
        length_unit="angstrom",
    )
    nl_block = TensorBlock(
        values=torch.rand(100, 3, 1, dtype=torch.float64),
        samples=Labels(
            [
                "first_atom",
                "second_atom",
                "cell_shift_a",
                "cell_shift_b",
                "cell_shift_c",
            ],
            torch.arange(100 * 5, dtype=torch.int64).reshape(100, 5),
        ),
        components=[Labels.range("xyz", 3)],
        properties=Labels.range("distance", 1),
    )
    system.add_pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True),
        nl_block,
    )
    system.add_pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False), nl_block
    )

    system.add_custom_data(
        "custom::my_data",
        TensorMap(
            Labels.single(),
            [metatensor_torch.block_from_array(torch.rand(10, 8, dtype=torch.float64))],
        ),
    )
    system.add_custom_data(
        "custom::more_data",
        TensorMap(
            Labels.single(),
            [metatensor_torch.block_from_array(torch.rand(22, 1, dtype=torch.float64))],
        ),
    )
    return system


@pytest.mark.parametrize("buffer", [True, False])
def test_save_load(tmpdir, buffer, system):
    if buffer:
        path_or_buffer = io.BytesIO()
    else:
        path_or_buffer = os.path.join(tmpdir, "system.mta")

    metatomic_torch.io.save(path_or_buffer, system)
    if buffer:
        path_or_buffer.seek(0)
    system_loaded = metatomic_torch.io.load_system(path_or_buffer)

    assert torch.equal(system.types, system_loaded.types)
    assert torch.equal(system.positions, system_loaded.positions)
    assert torch.equal(system.cell, system_loaded.cell)
    assert torch.equal(system.pbc, system_loaded.pbc)
    assert system_loaded.length_unit == "angstrom"

    neigbor_list_1 = system.pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True)
    )
    neighbor_list_1_loaded = system_loaded.pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True)
    )
    neighbor_list_2 = system.pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False)
    )
    neighbor_list_2_loaded = system_loaded.pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False)
    )
    assert metatensor_torch.equal_block(neigbor_list_1, neighbor_list_1_loaded)
    assert metatensor_torch.equal_block(neighbor_list_2, neighbor_list_2_loaded)

    assert set(system.known_custom_data()) == set(system_loaded.known_custom_data())
    assert metatensor_torch.equal(
        system.custom_data("custom::my_data"),
        system_loaded.custom_data("custom::my_data"),
    )
    assert metatensor_torch.equal(
        system.custom_data("custom::more_data"),
        system_loaded.custom_data("custom::more_data"),
    )


def test_save_load_tensor_buffer(system):
    buffer = metatomic_torch.io.save_buffer(system)
    system_loaded = metatomic_torch.io.load_system_buffer(buffer)

    assert torch.equal(system.types, system_loaded.types)
    assert torch.equal(system.positions, system_loaded.positions)
    assert torch.equal(system.cell, system_loaded.cell)
    assert torch.equal(system.pbc, system_loaded.pbc)
    assert system_loaded.length_unit == "angstrom"

    neigbor_list_1 = system.pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True)
    )
    neighbor_list_1_loaded = system_loaded.pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True)
    )
    neighbor_list_2 = system.pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False)
    )
    neighbor_list_2_loaded = system_loaded.pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False)
    )
    assert metatensor_torch.equal_block(neigbor_list_1, neighbor_list_1_loaded)
    assert metatensor_torch.equal_block(neighbor_list_2, neighbor_list_2_loaded)

    assert set(system.known_custom_data()) == set(system_loaded.known_custom_data())
    assert metatensor_torch.equal(
        system.custom_data("custom::my_data"),
        system_loaded.custom_data("custom::my_data"),
    )
    assert metatensor_torch.equal(
        system.custom_data("custom::more_data"),
        system_loaded.custom_data("custom::more_data"),
    )


def test_system_pickle(system):
    pickled = pickle.dumps(system)
    system_loaded = pickle.loads(pickled)

    assert torch.equal(system.types, system_loaded.types)
    assert torch.equal(system.positions, system_loaded.positions)
    assert torch.equal(system.cell, system_loaded.cell)
    assert torch.equal(system.pbc, system_loaded.pbc)
    assert system_loaded.length_unit == "angstrom"

    neigbor_list_1 = system.pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True)
    )
    neighbor_list_1_loaded = system_loaded.pairs(
        PairListOptions(cutoff=3.5, full_list=True, strict=True)
    )
    neighbor_list_2 = system.pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False)
    )
    neighbor_list_2_loaded = system_loaded.pairs(
        PairListOptions(cutoff=4.0, full_list=False, strict=False)
    )
    assert metatensor_torch.equal_block(neigbor_list_1, neighbor_list_1_loaded)
    assert metatensor_torch.equal_block(neighbor_list_2, neighbor_list_2_loaded)

    assert set(system.known_custom_data()) == set(system_loaded.known_custom_data())
    assert metatensor_torch.equal(
        system.custom_data("custom::my_data"),
        system_loaded.custom_data("custom::my_data"),
    )
    assert metatensor_torch.equal(
        system.custom_data("custom::more_data"),
        system_loaded.custom_data("custom::more_data"),
    )
