"""
Tests of the DFT-D3 plugin from Python. The CPU implementation is checked
against reference values in the C++ tests (`metatomic-core/tests/cxx`), here
the CUDA implementation is checked against the CPU one.
"""

import itertools
import textwrap

import numpy as np
import pytest
import torch
from metatensor import Labels, TensorBlock

import metatomic as mta
from metatomic import (
    Quantity,
    System,
    execute_model,
    load_model,
    load_plugin,
)


# small cutoffs (in Bohr) to keep the pair lists small
CUTOFF = 20.0
CN_CUTOFF = 15.0

ENERGY = Quantity(
    name="energy",
    unit="eV",
    sample_kind="system",
    gradients=["positions", "strain"],
)

ZERO_ENERGY_MODEL = textwrap.dedent(
    """
    import torch
    from metatensor import Labels, TensorBlock, TensorMap

    from metatomic import ModelCapabilities, ModelMetadata, Quantity, TorchModel


    class ZeroEnergy(TorchModel):
        def __init__(self):
            super().__init__()
            self.dtype = "float64"

        def set_options(self, options):
            self.dtype = options.pop("dtype", self.dtype)
            assert len(options) == 0

        def capabilities(self):
            return ModelCapabilities(
                atomic_types=[1, 6, 8, 18],
                interaction_range=0.0,
                length_unit="angstrom",
                supported_devices=["cuda", "cpu"],
                dtype=self.dtype,
                outputs=[Quantity(name="energy", unit="eV", sample_kind="system")],
            )

        def metadata(self):
            return ModelMetadata(name="zero energy")

        def forward(self, systems, selected_atoms, outputs):
            energies = torch.stack([0.0 * system.positions.sum() for system in systems])
            device = energies.device
            block = TensorBlock(
                values=energies.reshape(-1, 1),
                samples=Labels.range("system", len(systems)).to(
                    array_backend="torch", device=device
                ),
                components=[],
                properties=Labels.range("energy", 1).to(
                    array_backend="torch", device=device
                ),
            )
            keys = Labels.range("_", 1).to(array_backend="torch", device=device)
            return [TensorMap(keys, [block])]


    model = ZeroEnergy()
    """
)


@pytest.fixture(scope="module", autouse=True)
def dftd3_plugin():
    load_plugin(mta.testing.plugin_path("dftd3"))


@pytest.fixture(scope="module")
def zero_energy_script(tmp_path_factory):
    path = tmp_path_factory.mktemp("dftd3") / "zero-energy.py"
    path.write_text(ZERO_ENERGY_MODEL)
    return str(path)


def dftd3_model(script, dtype="float64", precision="mixed"):
    options = {
        "model": script,
        "model_plugin": "python",
        "model_options": f'{{"dtype": "{dtype}"}}',
        # PBE parameters
        "a1": "0.4289",
        "a2": "4.4407",
        "s8": "0.7875",
        "cutoff": str(CUTOFF),
        "cn_cutoff": str(CN_CUTOFF),
        "tail": "true",
        "precision": precision,
    }
    return load_model("metatomic-dftd3-model", options, "metatomic-dftd3-plugin")


def full_pairs(positions, cell, cutoff):
    """Brute-force full pair list, for a periodic ``cell``"""
    max_shift = [int(np.ceil(cutoff / np.linalg.norm(c))) + 1 for c in cell]
    shifts = itertools.product(*[range(-m, m + 1) for m in max_shift])

    samples = []
    vectors = []
    for shift in shifts:
        offset = np.array(shift) @ cell
        for i, j in itertools.product(range(len(positions)), repeat=2):
            if i == j and shift == (0, 0, 0):
                continue

            vector = positions[j] - positions[i] + offset
            if np.linalg.norm(vector) <= cutoff:
                samples.append([i, j, *shift])
                vectors.append(vector)

    samples = np.array(samples, dtype=np.int32)
    vectors = np.array(vectors).reshape(-1, 3)

    # sorted by first atom, as most engines give them
    order = np.argsort(samples[:, 0], kind="stable")
    return samples[order], vectors[order]


def make_system(model, types, positions, cell, dtype, shuffle_pairs):
    system = System(
        np.array(types, dtype=np.int32),
        positions.astype(dtype),
        cell.astype(dtype),
        np.array([True, True, True]),
        length_unit="angstrom",
    )

    # the pair list requested by DFT-D3
    (options,) = model.requested_pair_lists([ENERGY])
    samples, vectors = full_pairs(positions, cell, options.cutoff)
    if shuffle_pairs:
        order = np.random.default_rng(0).permutation(len(samples))
        samples = samples[order]
        vectors = vectors[order]

    system.add_pairs(
        options,
        TensorBlock(
            values=vectors.reshape(-1, 3, 1).astype(dtype),
            samples=Labels(
                [
                    "first_atom",
                    "second_atom",
                    "cell_shift_a",
                    "cell_shift_b",
                    "cell_shift_c",
                ],
                samples,
            ),
            components=[Labels.range("xyz", 3)],
            properties=Labels.range("distance", 1),
        ),
    )
    return system


def make_systems(model, dtype=np.float64, shuffle_pairs=False):
    rng = np.random.default_rng(42)

    # water and methane in a periodic box
    types = [8, 1, 1, 6, 1, 1, 1, 1]
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [3.0, 3.0, 3.0],
            [3.63, 3.63, 3.63],
            [2.37, 2.37, 3.63],
            [2.37, 3.63, 2.37],
            [3.63, 2.37, 2.37],
        ]
    )
    positions += 0.05 * rng.standard_normal(positions.shape)
    cell = np.array([[6.5, 0.0, 0.0], [0.3, 6.0, 0.0], [0.0, -0.2, 7.0]])
    molecules = make_system(model, types, positions, cell, dtype, shuffle_pairs)

    # argon crystal
    types = [18, 18]
    positions = np.array([[0.0, 0.0, 0.0], [1.9, 1.9, 1.9]])
    cell = 3.8 * np.eye(3)
    argon = make_system(model, types, positions, cell, dtype, shuffle_pairs)

    return [molecules, argon]


def compute(model, systems):
    block = execute_model(model, systems, [ENERGY], check_consistency=True)[0].block()
    return {
        "energy": block.values,
        "positions": block.gradient("positions").values,
        "strain": block.gradient("strain").values,
    }


def to_numpy(array):
    # the outputs of the (torch) wrapped model are torch tensors
    if isinstance(array, torch.Tensor):
        return array.cpu().numpy()
    return np.asarray(array)


def check_close(actual, expected, rtol, atol):
    for key in ["energy", "positions", "strain"]:
        np.testing.assert_allclose(
            to_numpy(actual[key]),
            to_numpy(expected[key]),
            rtol=rtol,
            atol=atol,
            err_msg=key,
        )


def test_cpu_float32(zero_energy_script):
    # the CPU implementation computes in double, and only the inputs and outputs
    # are in float
    model = dftd3_model(zero_energy_script)
    reference = compute(model, make_systems(model))
    assert np.all(to_numpy(reference["energy"]) < 0.0)

    model = dftd3_model(zero_energy_script, dtype="float32")
    results = compute(model, make_systems(model, np.float32))
    check_close(results, reference, rtol=1e-5, atol=1e-6)


def test_cpu_torch(zero_energy_script):
    model = dftd3_model(zero_energy_script)
    reference = compute(model, make_systems(model))

    systems = []
    for system in make_systems(model):
        system.arrays_backend = "torch"
        systems.append(system)

    results = compute(model, systems)
    check_close(results, reference, rtol=1e-12, atol=1e-15)


def cuda_systems(model, dtype, shuffle_pairs=False):
    systems = []
    for system in make_systems(model, dtype, shuffle_pairs):
        system.arrays_backend = "torch"
        systems.append(system.to(device="cuda"))
    return systems


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("precision", ["mixed", "fp64"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shuffle_pairs", [False, True])
def test_cuda(zero_energy_script, precision, dtype, shuffle_pairs):
    model = dftd3_model(zero_energy_script)
    reference = compute(model, make_systems(model))

    model = dftd3_model(zero_energy_script, dtype=dtype, precision=precision)
    systems = cuda_systems(model, getattr(np, dtype), shuffle_pairs)
    results = compute(model, systems)
    for value in results.values():
        assert value.device.type == "cuda"

    if precision == "fp64" and dtype == "float64":
        rtol, atol = 1e-10, 1e-14
    else:
        rtol, atol = 1e-4, 1e-6

    check_close(results, reference, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_stream(zero_energy_script):
    model = dftd3_model(zero_energy_script, precision="fp64")
    reference = compute(model, make_systems(model))

    side_stream = torch.cuda.Stream()
    with torch.cuda.stream(side_stream):
        systems = cuda_systems(model, np.float64)
        results = compute(model, systems)
    side_stream.synchronize()

    check_close(results, reference, rtol=1e-10, atol=1e-14)
